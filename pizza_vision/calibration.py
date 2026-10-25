"""Camera <-> table calibration.

One least-squares problem, two ways to feed it:

* provisional ("bootstrap"): no tape measure needed. Cues already in the scene: the two
  tape crosses (they define the frame), the pizza outline with its nominal diameter (the
  scale), a right-angled table corner and the parallel factory edges of the kraft sheet
  (the perspective), and long straight edges (the lens distortion).
* measured: the same plus tape-measured distances between crosses. With a measured
  triangle of crosses the scale and shape no longer depend on the pizza's nominal size.

The solver returns the camera model with a parameter covariance, so every pixel converted
to millimetres downstream carries the calibration's own uncertainty.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import features as F
from .config import Config
from .geometry import CameraModel

MARK_SIGMA_PX = 0.8  # cross centre localisation
DIST_SIGMA_MM = 2.0  # tape-measure reading
CIRCLE_SIGMA_MM = 3.0  # hand-made pizza is not a perfect circle
PLUMB_SIGMA_PX = 1.5
ANGLE_SIGMA = {"right_angle": 0.01, "parallel": 0.015}  # radians (~0.6 and ~0.9 degrees)
SCHEMA = "pizza_vision.calibration/v1"


@dataclass
class Inputs:
    width: int
    height: int
    origin: str
    axis: str
    marks_px: dict[str, np.ndarray]
    distances: list[tuple[str, str, float]] = field(default_factory=list)
    lines: dict[str, np.ndarray] = field(default_factory=dict)
    plumb: list[str] = field(default_factory=list)
    angles: list[tuple[str, str, str]] = field(default_factory=list)  # (kind, line_a, line_b)
    # approximate distance between two parallel edges, e.g. the kraft sheet's length
    line_distances: list[tuple[str, str, float, float]] = field(default_factory=list)
    circle_px: np.ndarray | None = None
    circle_r_mm: tuple[float, float] = (140.0, 5.0)  # nominal, sigma
    circle_z_mm: float = 10.0


@dataclass
class Calibration:
    camera: CameraModel
    status: str  # "provisional" | "measured"
    method: str
    created: str
    marks: dict[str, dict]
    residuals: dict
    expected_error_mm: dict
    predictions: dict
    notes: list[str]
    frame: str = (
        "table: origin at cross R, +x right as seen from the camera, "
        "+y from cross F toward R (toward the robot), +z up, millimetres"
    )

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "status": self.status,
            "method": self.method,
            "created": self.created,
            "frame": self.frame,
            "camera": self.camera.to_dict(),
            "marks": self.marks,
            "residuals": self.residuals,
            "expected_error_mm": self.expected_error_mm,
            "predictions": self.predictions,
            "notes": self.notes,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "Calibration | None":
        if not Path(path).exists():
            return None
        d = json.loads(Path(path).read_text())
        return cls(
            CameraModel.from_dict(d["camera"]),
            d["status"],
            d["method"],
            d["created"],
            d["marks"],
            d["residuals"],
            d["expected_error_mm"],
            d["predictions"],
            d["notes"],
            d.get("frame", cls.frame),
        )


# ------------------------------------------------------------------ inputs from an image


def gather(img: np.ndarray, cfg: Config, pizza_boundary: np.ndarray | None) -> Inputs:
    """Refine marks and edge lines in `img` from the hints in the station config."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resp = F.cross_response(gray)
    marks = {}
    for name, m in cfg.marks.items():
        p, strength = F.find_cross(gray, m.px_hint, response=resp)
        if strength > 15:
            marks[name] = p
    lines = {}
    for name, hnt in cfg.line_hints.items():
        pts = F.edge_points_along(gray, hnt.p0, hnt.p1, hnt.polarity, hnt.halfwidth, skip=hnt.skip)
        if len(pts) >= 10:
            lines[name] = pts
    inp = Inputs(w, h, cfg.origin_mark, cfg.axis_mark, marks, list(cfg.distances_mm), lines)
    inp.line_distances = [g for g in cfg.line_distances_mm if g[0] in lines and g[1] in lines]
    inp.plumb = [n for n in ("table_far", "table_right", "sheet_bottom") if n in lines]
    if "table_far" in lines and "table_right" in lines:
        inp.angles.append(("right_angle", "table_far", "table_right"))
    if "sheet_top" in lines and "sheet_bottom" in lines:
        inp.angles.append(("parallel", "sheet_top", "sheet_bottom"))
    if pizza_boundary is not None and len(pizza_boundary) >= 20:
        inp.circle_px = pizza_boundary
        inp.circle_r_mm = (cfg.scene.pizza_diameter_mm / 2, cfg.scene.pizza_diameter_sigma_mm / 2)
        inp.circle_z_mm = cfg.scene.pizza_edge_height_mm
    return inp


def pizza_arc_for_calibration(img: np.ndarray) -> np.ndarray | None:
    """Reliable part of the pizza outline for the bootstrap (no camera model yet).

    Seeds on the sauce, traces the outline with the polar DP and keeps the near half and
    sides, where the bright crust meets the darker kraft. The far side is skipped: there
    the crust is in shade and the table edge behind it is a stronger, wrong edge.
    """
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sauce = (((hh <= 12) | (hh >= 172)) & (ss >= 90) & (vv >= 40)).astype(np.uint8) * 255
    sauce = cv2.morphologyEx(
        sauce, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    n, _, stats, cent = cv2.connectedComponentsWithStats(sauce)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    r_s = np.sqrt(stats[k, cv2.CC_STAT_AREA] / np.pi)
    pts, strength, ang = F.polar_boundary(lab, cent[k], 0.9 * r_s, 1.5 * r_s)
    deg = np.degrees(ang)
    keep = ((deg > 345) | (deg < 195)) & (strength > 15)
    return pts[keep] if keep.sum() >= 20 else None


# ------------------------------------------------------------------ solver


class _Problem:
    def __init__(self, inp: Inputs):
        self.inp = inp
        self.extra = sorted(n for n in inp.marks_px if n not in (inp.origin, inp.axis))
        known = set(inp.marks_px) | {inp.origin, inp.axis}
        self.extra += sorted({n for a, b, _ in inp.distances for n in (a, b)} - known)
        self.n_cam = 8
        self.i_axis = 8
        self.i_marks = 9
        self.i_circle = 9 + 2 * len(self.extra)
        self.use_circle = inp.circle_px is not None
        self.size = self.i_circle + (3 if self.use_circle else 0)

    def cam(self, q) -> CameraModel:
        return CameraModel.from_params(q[:8], self.inp.width, self.inp.height)

    def mark_xyz(self, q, name) -> np.ndarray:
        if name == self.inp.origin:
            return np.zeros(3)
        if name == self.inp.axis:
            return np.array([0.0, -q[self.i_axis], 0.0])
        i = self.i_marks + 2 * self.extra.index(name)
        return np.array([q[i], q[i + 1], 0.0])

    def line_dir(self, cam, pts) -> np.ndarray:
        P = cam.backproject(pts, 0.0)[:, :2]
        P = P[np.isfinite(P).all(axis=1)]
        if len(P) < 2:  # trial pose puts the edge behind the camera: neutral direction
            return np.array([1.0, 0.0])
        _, _, vt = np.linalg.svd(P - P.mean(axis=0))
        return vt[0]

    def line_gap(self, cam, a: str, b: str) -> float:
        """Distance on the table between two (nearly parallel) edges: centre of a to line b."""
        Pa = cam.backproject(self.inp.lines[a], 0.0)[:, :2]
        Pb = cam.backproject(self.inp.lines[b], 0.0)[:, :2]
        Pa, Pb = Pa[np.isfinite(Pa).all(axis=1)], Pb[np.isfinite(Pb).all(axis=1)]
        if len(Pa) < 1 or len(Pb) < 2:
            return 1e4  # trial pose puts an edge behind the camera: a large residual
        cb = Pb.mean(axis=0)
        _, _, vt = np.linalg.svd(Pb - cb)
        return float(abs((Pa.mean(axis=0) - cb) @ vt[1]))

    def residuals(self, q) -> np.ndarray:
        inp, cam, r = self.inp, self.cam(q), []
        for name, px in inp.marks_px.items():
            r.extend((cam.project(self.mark_xyz(q, name)[None])[0] - px) / MARK_SIGMA_PX)
        for a, b, d in inp.distances:
            r.append(
                (np.linalg.norm(self.mark_xyz(q, a) - self.mark_xyz(q, b)) - d) / DIST_SIGMA_MM
            )
        for name in inp.plumb:
            pts = inp.lines[name]
            und = cam._undistort(pts) * cam.f
            c = und.mean(axis=0)
            _, _, vt = np.linalg.svd(und - c)
            r.extend(((und - c) @ vt[1]) / PLUMB_SIGMA_PX / np.sqrt(len(pts) / 15))
        for kind, a, b in inp.angles:
            da, db = self.line_dir(cam, inp.lines[a]), self.line_dir(cam, inp.lines[b])
            v = da @ db if kind == "right_angle" else da[0] * db[1] - da[1] * db[0]
            r.append(float(v) / ANGLE_SIGMA[kind])
        for a, b, d, sigma in inp.line_distances:
            r.append((self.line_gap(cam, a, b) - d) / sigma)
        if self.use_circle:
            cx, cy, rad = q[self.i_circle : self.i_circle + 3]
            P = cam.backproject(inp.circle_px, inp.circle_z_mm)
            res = np.linalg.norm(P[:, :2] - [cx, cy], axis=1) - rad
            res = np.nan_to_num(res, nan=50.0)
            r.extend(res / CIRCLE_SIGMA_MM / np.sqrt(len(res) / 20))
            r.append((rad - inp.circle_r_mm[0]) / inp.circle_r_mm[1])
        r.append((q[0] - np.log(0.45 * inp.width)) / 1.0)  # very weak focal-length prior
        r.append(q[1] / 0.3)  # weak distortion prior
        return np.asarray(r, float)

    def initial(self, init: CameraModel | None) -> np.ndarray:
        inp = self.inp
        if init is not None:
            cam = init.scaled(inp.width, inp.height) if init.width != inp.width else init
        else:
            # camera above the front edge looking toward the robot: a generic starting pose
            C = np.array([0.0, -800.0, 700.0])
            look = np.array([0.0, -250.0, 0.0])
            z = look - C
            z /= np.linalg.norm(z)
            x = np.array([1.0, 0.0, 0.0])
            y = np.cross(z, x)
            R = np.vstack([x, y, z])
            cam = CameraModel(
                0.6 * inp.width, 0.0, cv2.Rodrigues(R)[0].ravel(), -R @ C, inp.width, inp.height
            )
        q = np.zeros(self.size)
        q[:8] = cam.params()
        q[self.i_axis] = 350.0
        if inp.origin in inp.marks_px and inp.axis in inp.marks_px:
            P = cam.backproject(np.array([inp.marks_px[inp.origin], inp.marks_px[inp.axis]]), 0)
            if np.isfinite(P).all():
                q[self.i_axis] = float(np.linalg.norm(P[1] - P[0]))
        for k, name in enumerate(self.extra):
            if name in inp.marks_px:
                P = cam.backproject(inp.marks_px[name][None], 0)[0]
                if np.isfinite(P).all():
                    q[self.i_marks + 2 * k : self.i_marks + 2 * k + 2] = P[:2]
        if self.use_circle:
            P = cam.backproject(inp.circle_px, inp.circle_z_mm)
            P = P[np.isfinite(P).all(axis=1)]
            c = P[:, :2].mean(axis=0) if len(P) else np.array([0.0, -200.0])
            q[self.i_circle : self.i_circle + 3] = [c[0], c[1], inp.circle_r_mm[0]]
        return q


def solve(inp: Inputs, init: CameraModel | None = None, method: str = "bootstrap") -> Calibration:
    if inp.origin not in inp.marks_px or inp.axis not in inp.marks_px:
        raise ValueError(f"both frame crosses must be visible: found {sorted(inp.marks_px)}")
    prob = _Problem(inp)
    q0 = prob.initial(init)
    sol = least_squares(
        prob.residuals, q0, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=4000
    )
    q = sol.x
    r = prob.residuals(q)
    dof = max(1, len(r) - len(q))
    s2 = max(1.0, float(r @ r) / dof)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * s2
    cam = CameraModel.from_params(q[:8], inp.width, inp.height, cov[:8, :8])

    marks = {}
    for name in [inp.origin, inp.axis] + prob.extra:
        xyz = prob.mark_xyz(q, name)
        entry = {"table_mm": xyz.round(2).tolist()}
        if name in inp.marks_px:
            entry["px"] = np.round(inp.marks_px[name], 2).tolist()
            entry["reproj_err_px"] = round(
                float(np.linalg.norm(cam.project(xyz[None])[0] - inp.marks_px[name])), 2
            )
        marks[name] = entry

    residuals = {
        "marks_rms_px": _rms([m["reproj_err_px"] for m in marks.values() if "reproj_err_px" in m])
    }
    for name in inp.plumb:
        und = cam._undistort(inp.lines[name]) * cam.f
        c = und.mean(axis=0)
        _, _, vt = np.linalg.svd(und - c)
        residuals[f"straightness_{name}_rms_px"] = _rms((und - c) @ vt[1])
    for kind, a, b in inp.angles:
        da, db = prob.line_dir(cam, inp.lines[a]), prob.line_dir(cam, inp.lines[b])
        ang = np.degrees(np.arccos(np.clip(abs(da @ db), 0, 1)))
        residuals[f"angle_{a}_{b}_deg"] = round(float(ang), 2)
    for a, b, d in inp.distances:
        got = float(np.linalg.norm(prob.mark_xyz(q, a) - prob.mark_xyz(q, b)))
        residuals[f"distance_{a}_{b}_err_mm"] = round(got - d, 2)
    for a, b, d, _ in inp.line_distances:
        residuals[f"gap_{a}_{b}_err_mm"] = round(prob.line_gap(cam, a, b) - d, 1)

    predictions = {}
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    predictions[f"distance_{inp.origin}_{inp.axis}_mm"] = [
        round(float(q[prob.i_axis]), 1),
        round(float(sd[prob.i_axis]), 1),
    ]
    if prob.use_circle:
        i = prob.i_circle
        P = cam.backproject(inp.circle_px, inp.circle_z_mm)
        res = np.linalg.norm(P[:, :2] - q[i : i + 2], axis=1) - q[i + 2]
        residuals["pizza_outline_rms_mm"] = _rms(res[np.isfinite(res)])
        predictions["pizza_diameter_mm"] = [
            round(float(2 * q[i + 2]), 1),
            round(float(2 * sd[i + 2]), 1),
        ]
    predictions["camera_centre_table_mm"] = cam.centre.round(1).tolist()
    predictions["camera_tilt_from_vertical_deg"] = round(
        float(np.degrees(np.arccos(np.clip(-cam.R[2, 2], -1, 1)))), 1
    )
    predictions["horizontal_fov_deg"] = round(
        float(np.degrees(2 * np.arctan(inp.width / 2 / cam.f))), 1
    )

    measured = _distances_span_triangle(inp.distances)
    status = "measured" if measured else "provisional"
    notes = []
    if not measured:
        gaps = "".join(f", {a}-{b} {d:.0f} +/- {s:.0f} mm" for a, b, d, s in inp.line_distances)
        notes.append(
            "Scale comes from approximate values: the pizza's nominal diameter "
            f"({2 * inp.circle_r_mm[0]:.0f} +/- {2 * inp.circle_r_mm[1]:.0f} mm){gaps}; "
            "perspective from scene edges. Add tape-measured distances between crosses "
            "(see README) to make it 'measured'."
        )
    notes.append("Robot base frame is not registered: robot_mm stays null until it is.")
    return Calibration(
        cam,
        status,
        method,
        time.strftime("%Y-%m-%dT%H:%M:%S"),
        marks,
        residuals,
        {},
        predictions,
        notes,
    )


def _rms(v) -> float:
    v = np.asarray(v, float)
    return round(float(np.sqrt(np.mean(v * v))), 3) if len(v) else 0.0


def _distances_span_triangle(distances) -> bool:
    """True when measured distances pin down at least three crosses in 2D (a triangle)."""
    pairs = {frozenset((a, b)) for a, b, _ in distances}
    names = {n for p in pairs for n in p}
    for a in names:
        for b in names:
            for c in names:
                if (
                    len({a, b, c}) == 3
                    and {frozenset((a, b)), frozenset((b, c)), frozenset((a, c))} <= pairs
                ):
                    return True
    return False


def expected_errors(cal: Calibration, cfg: Config) -> dict:
    """Calibration-only 1-sigma error over the workspace (mm), on a coarse grid."""
    xs = np.linspace(*cfg.scene.workspace_x_mm, 9)
    ys = np.linspace(*cfg.scene.workspace_y_mm, 9)
    G = np.array([[x, y, 0.0] for x in xs for y in ys])
    uv = cal.camera.project(G)
    ok = (
        np.isfinite(uv).all(axis=1)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < cal.camera.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < cal.camera.height)
    )
    s = cal.camera.calibration_sigma_mm(uv[ok])
    norm = np.linalg.norm(s, axis=1)
    return {
        "workspace_rms": round(float(np.sqrt(np.mean(norm**2))), 1),
        "workspace_max": round(float(norm.max()), 1),
        "note": "1-sigma from the calibration fit only; detection noise is added per object",
    }


def drift_px(cal: Calibration, img: np.ndarray, min_strength: float = 25.0) -> dict:
    """Where the frame crosses are now vs. at calibration: a bumped camera shows up here."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resp = F.cross_response(gray)
    out = {}
    for name, m in cal.marks.items():
        if "px" not in m:
            continue
        p, strength = F.find_cross(gray, m["px"], search=12, response=resp)
        out[name] = (
            round(float(np.linalg.norm(p - m["px"])), 2) if strength >= min_strength else None
        )
    return out
