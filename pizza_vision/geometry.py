"""Camera model: pixels <-> table-frame millimetres, plus small fitting helpers.

Table frame (all physical coordinates in this package):
    origin  the robot-side tape cross "R"
    +x      to the right as seen from the camera / front of the table (live-view right)
    +y      toward the robot (live-view up), along the line from the front cross "F" to "R"
    +z      up from the table surface
Pixel frame: (u, v) in the captured image, origin top-left, u right, v down.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

# Parameter vector layout used by the calibration solver and the covariance.
PARAM_NAMES = ("log_f", "k1", "r1", "r2", "r3", "t1", "t2", "t3")


@dataclass
class CameraModel:
    """Natural pinhole (square pixels, centred principal point) + one radial distortion term."""

    f: float
    k1: float
    rvec: np.ndarray  # table -> camera rotation (Rodrigues)
    tvec: np.ndarray  # table -> camera translation, mm
    width: int
    height: int
    cov: np.ndarray | None = field(default=None, repr=False)  # 8x8 over PARAM_NAMES
    pp: tuple[float, float] | None = None  # principal point; None = image centre

    @property
    def cx(self) -> float:
        return self.pp[0] if self.pp else (self.width - 1) / 2

    @property
    def cy(self) -> float:
        return self.pp[1] if self.pp else (self.height - 1) / 2

    def cropped(self, x0: int, y0: int, w: int, h: int) -> "CameraModel":
        """The same camera seen through a crop of the image starting at (x0, y0)."""
        return CameraModel(
            self.f, self.k1, self.rvec, self.tvec, w, h, self.cov, (self.cx - x0, self.cy - y0)
        )

    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(np.asarray(self.rvec, float))[0]

    @property
    def centre(self) -> np.ndarray:
        """Camera centre in the table frame, mm."""
        return -self.R.T @ np.asarray(self.tvec, float)

    # -------------------------------------------------------------- parameters

    def params(self) -> np.ndarray:
        return np.r_[np.log(self.f), self.k1, np.ravel(self.rvec), np.ravel(self.tvec)]

    @classmethod
    def from_params(cls, p, width: int, height: int, cov=None, pp=None) -> "CameraModel":
        p = np.asarray(p, float)
        return cls(
            float(np.exp(p[0])), float(p[1]), p[2:5].copy(), p[5:8].copy(), width, height, cov, pp
        )

    def scaled(self, width: int, height: int) -> "CameraModel":
        """Same camera at another resolution with the same aspect ratio (e.g. 1920x1080)."""
        s = width / self.width
        if abs(height / self.height - s) > 1e-3:
            raise ValueError(
                f"calibration is {self.width}x{self.height}; {width}x{height} "
                "has a different aspect ratio (different sensor crop) - recalibrate"
            )
        cov = None
        if self.cov is not None:
            cov = self.cov.copy()  # log f shifts by a constant; k1 is in normalised units
        pp = (
            None
            if self.pp is None
            else ((self.pp[0] + 0.5) * s - 0.5, (self.pp[1] + 0.5) * s - 0.5)
        )
        return CameraModel(self.f * s, self.k1, self.rvec, self.tvec, width, height, cov, pp)

    # -------------------------------------------------------------- projection

    def _distort(self, xn: np.ndarray) -> np.ndarray:
        r2 = np.sum(xn * xn, axis=1, keepdims=True)
        return xn * (1 + self.k1 * r2)

    def _undistort(self, uv: np.ndarray) -> np.ndarray:
        xd = (np.asarray(uv, float).reshape(-1, 2) - [self.cx, self.cy]) / self.f
        xu = xd.copy()
        for _ in range(10):  # fixed point of x_d = x_u (1 + k1 |x_u|^2)
            xu = xd / (1 + self.k1 * np.sum(xu * xu, axis=1, keepdims=True))
        return xu

    def project(self, X) -> np.ndarray:
        """Table-frame points (N,3) mm -> pixels (N,2). Points behind the camera give NaN."""
        X = np.asarray(X, float).reshape(-1, 3)
        Xc = X @ self.R.T + np.ravel(self.tvec)
        z = Xc[:, 2:3]
        with np.errstate(divide="ignore", invalid="ignore"):
            xn = np.where(z > 1e-6, Xc[:, :2] / z, np.nan)
        return self._distort(xn) * self.f + [self.cx, self.cy]

    def backproject(self, uv, z: float | np.ndarray = 0.0) -> np.ndarray:
        """Pixels (N,2) -> table-frame points (N,3) on the horizontal plane at height z mm."""
        xn = self._undistort(uv)
        rays = np.c_[xn, np.ones(len(xn))] @ self.R  # R^T d, as rows
        C = self.centre
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (np.asarray(z, float) - C[2]) / rays[:, 2]
        s = np.where(s > 0, s, np.nan)  # plane behind the camera
        return C + rays * s[:, None]

    def mm_per_px(self, uv, z: float = 0.0) -> np.ndarray:
        """Local ground resolution (mm per pixel along u and v) at the given pixels."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        P0 = self.backproject(uv, z)
        Pu = self.backproject(uv + [1, 0], z)
        Pv = self.backproject(uv + [0, 1], z)
        return np.c_[np.linalg.norm(Pu - P0, axis=1), np.linalg.norm(Pv - P0, axis=1)]

    def pixel_jacobian(self, uv, z: float = 0.0) -> np.ndarray:
        """d(table x,y)/d(u,v) at each pixel: (N,2,2). Used to turn pixel noise into mm."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        Ju = self.backproject(uv + [0.5, 0], z)[:, :2] - self.backproject(uv - [0.5, 0], z)[:, :2]
        Jv = self.backproject(uv + [0, 0.5], z)[:, :2] - self.backproject(uv - [0, 0.5], z)[:, :2]
        return np.stack([Ju, Jv], axis=2)

    def calibration_sigma_mm(self, uv, z: float = 0.0) -> np.ndarray:
        """1-sigma table-position uncertainty (sx, sy) from the calibration covariance alone."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        if self.cov is None:
            return np.full((len(uv), 2), np.nan)
        p0 = self.params()
        base = self.backproject(uv, z)[:, :2]
        J = np.zeros((len(uv), 2, len(p0)))
        for k in range(len(p0)):
            step = 1e-6 * max(1.0, abs(p0[k]))
            pk = p0.copy()
            pk[k] += step
            m = CameraModel.from_params(pk, self.width, self.height, pp=self.pp)
            J[:, :, k] = (m.backproject(uv, z)[:, :2] - base) / step
        S = np.einsum("nik,kl,njl->nij", J, self.cov, J)
        return np.sqrt(np.clip(np.stack([S[:, 0, 0], S[:, 1, 1]], 1), 0, None))

    def circle_px(self, centre_xy, radius: float, z: float = 0.0, n: int = 120) -> np.ndarray:
        """Image outline of a horizontal circle (table frame), as an (n,2) polygon."""
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        X = np.c_[
            centre_xy[0] + radius * np.cos(t), centre_xy[1] + radius * np.sin(t), np.full(n, z)
        ]
        return self.project(X)

    # -------------------------------------------------------------- persistence

    def to_dict(self) -> dict:
        d = {
            "f_px": self.f,
            "cx_px": self.cx,
            "cy_px": self.cy,
            "k1": self.k1,
            "rvec": np.ravel(self.rvec).tolist(),
            "tvec_mm": np.ravel(self.tvec).tolist(),
            "image_size": [self.width, self.height],
            "camera_centre_table_mm": self.centre.round(1).tolist(),
            "param_names": list(PARAM_NAMES),
        }
        if self.cov is not None:
            d["param_covariance"] = self.cov.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CameraModel":
        cov = np.array(d["param_covariance"]) if "param_covariance" in d else None
        w, h = d["image_size"]
        return cls(
            float(d["f_px"]),
            float(d["k1"]),
            np.array(d["rvec"], float),
            np.array(d["tvec_mm"], float),
            int(w),
            int(h),
            cov,
        )


# ------------------------------------------------------------------ fitting helpers


def fit_circle(P: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Algebraic (Kasa) circle fit to (N,2) points, optionally weighted."""
    P = np.asarray(P, float)
    w = np.ones(len(P)) if w is None else np.asarray(w, float)
    A = np.c_[2 * P, np.ones(len(P))] * w[:, None]
    b = np.sum(P * P, axis=1) * w
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.array([cx, cy]), float(np.sqrt(max(c + cx * cx + cy * cy, 0.0)))


def fit_circle_robust(P: np.ndarray, iters: int = 8, c_huber: float = 1.5):
    """Geometric circle fit with Huber reweighting (IRLS). Returns centre, radius, residuals."""
    c, r = fit_circle(P)
    for _ in range(iters):
        d = np.linalg.norm(P - c, axis=1)
        res = d - r
        s = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-6
        w = np.minimum(1.0, c_huber * s / (np.abs(res) + 1e-9))
        # Gauss-Newton step on the geometric residual with weights w
        u = (P - c) / d[:, None]
        J = np.c_[-u, -np.ones(len(P))]
        Wsq = np.sqrt(w)
        step, *_ = np.linalg.lstsq(J * Wsq[:, None], -res * Wsq, rcond=None)
        c = c + step[:2]
        r = r + step[2]
        if np.linalg.norm(step) < 1e-4:
            break
    res = np.linalg.norm(P - c, axis=1) - r
    return c, float(r), res
