"""Pizza: a circle lying on the table, located where its projected outline meets image edges.

The crust and the kraft sheet have nearly the same colour, and the outline's contrast
flips sign around the pizza (bright crust on shaded kraft at the front, shaded crust on
lit kraft at the back). So instead of thresholding colours, search the circle itself:
with a calibrated camera, a centre (x, y) and radius r on the table project to a known
outline in the image. Score each candidate by the edge strength across that outline,
ignoring samples covered by the arm, then refine every sample to the nearest edge and
fit the circle robustly in millimetres.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from . import features as F
from .geometry import CameraModel, fit_circle_robust

N_SAMPLES = 96
WRONG_POLARITY_WEIGHT = 0.35  # inner sauce->crust edges have the opposite sign; trust them less
INSIDE_PX = 4.0  # where "just inside the outline" is sampled
RADIUS_PRIOR_SIGMA_MM = 8.0  # soft preference for the configured diameter in the coarse search


@dataclass
class PizzaFit:
    centre_mm: np.ndarray  # (x, y), table frame
    radius_mm: float
    outline_px: np.ndarray  # fitted circle as an image polygon (at the crust height)
    edge_px: np.ndarray  # per-sample edge points (N_SAMPLES, 2), NaN when none
    inlier: np.ndarray  # (N_SAMPLES,) bool
    occluded: np.ndarray  # (N_SAMPLES,) bool
    visible_frac: float
    support_frac: float  # inliers / visible samples
    resid_rms_mm: float
    cov_mm: np.ndarray  # 3x3 covariance of (cx, cy, r) from the fit
    score: float


@dataclass
class EdgeField:
    gx: np.ndarray
    gy: np.ndarray
    red: np.ndarray  # 0..1, how tomato-red each pixel is


def edge_field(lab: np.ndarray) -> EdgeField:
    """Gradient of (L - 0.5 * chroma): crust (bright, grey) -> kraft (darker, tan) is negative.

    Plus a redness map: the sauce is strongly red (a* ~ +25), crust and kraft are not (~ +3..6).
    """
    L = lab[..., 0].astype(np.float32)
    a = lab[..., 1].astype(np.float32) - 128
    C = np.hypot(a, lab[..., 2].astype(np.float32) - 128)
    s = cv2.GaussianBlur(L - 0.5 * C, (0, 0), 1.5)
    red = np.clip((cv2.GaussianBlur(a, (0, 0), 2.0) - 9.0) / 9.0, 0, 1)
    return EdgeField(
        cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3) / 8,
        cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3) / 8,
        red,
    )


def _sample(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear lookup at arbitrary (..., 2) pixel positions (0 outside the image)."""
    shp = uv.shape[:-1]
    flat = np.nan_to_num(uv.reshape(-1, 2).astype(np.float32), nan=-10.0)
    n = len(flat)
    cols = 4096  # remap maps must stay below 32767 per side
    rows = -(-n // cols)
    pad = np.full((rows * cols - n, 2), -10.0, np.float32)
    m = np.vstack([flat, pad]).reshape(rows, cols, 2)
    out = cv2.remap(
        img, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return out.reshape(-1)[:n].reshape(shp)


def _outline(cam: CameraModel, cx, cy, r, z, theta):
    """Projected outline points and outward image normals for circles (broadcast over cx,cy,r)."""
    c, s = np.cos(theta), np.sin(theta)
    X = np.stack(
        [
            cx[..., None] + r[..., None] * c,
            cy[..., None] + r[..., None] * s,
            np.full(np.broadcast_shapes(np.shape(cx[..., None]), theta.shape), z),
        ],
        -1,
    )
    shp = X.shape[:-1]
    uv = cam.project(X.reshape(-1, 3)).reshape(*shp, 2)
    X2 = X.copy()
    X2[..., 0] += 2.0 * c
    X2[..., 1] += 2.0 * s
    uv2 = cam.project(X2.reshape(-1, 3)).reshape(*shp, 2)
    n = uv2 - uv
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    return uv, n


def _polar_score(ef: EdgeField, uv, n, red_penalty: bool):
    """Edge strength across the outline. With red_penalty, an outline that has tomato sauce
    just inside it scores zero: that is the inner sauce->crust edge, not the pizza's rim.
    Used for choosing the circle only; the sub-pixel refinement runs without it."""
    g = _sample(ef.gx, uv) * n[..., 0] + _sample(ef.gy, uv) * n[..., 1]
    s = np.maximum(0, -g) + WRONG_POLARITY_WEIGHT * np.maximum(0, g)
    if red_penalty:
        s = s * (1.0 - _sample(ef.red, uv - INSIDE_PX * n))
    return s


def fit_pizza(
    cam: CameraModel,
    ef: EdgeField,
    occlusion: np.ndarray,
    seed_mm,
    r_nominal: float,
    z_edge: float,
    search_mm: float = 40.0,
    r_range: tuple[float, float] = (-20.0, 25.0),
) -> PizzaFit | None:
    h, w = ef.gx.shape
    theta = np.linspace(0, 2 * np.pi, N_SAMPLES, endpoint=False)
    occ_f = (occlusion > 0).astype(np.float32)

    def score_grid(cxs, cys, rs):
        CX, CY, RR = np.meshgrid(cxs, cys, rs, indexing="ij")
        uv, n = _outline(cam, CX, CY, RR, z_edge, theta)
        inside = (uv[..., 0] >= 1) & (uv[..., 0] < w - 2) & (uv[..., 1] >= 1) & (uv[..., 1] < h - 2)
        vis = inside & (_sample(occ_f, uv) < 0.5)
        sc = np.where(vis, _polar_score(ef, uv, n, True), 0.0)
        nvis = vis.sum(-1)
        mean = sc.sum(-1) / np.maximum(nvis, 1)
        mean[nvis < 0.3 * N_SAMPLES] = 0.0
        mean *= np.exp(-0.5 * ((RR - r_nominal) / RADIUS_PRIOR_SIGMA_MM) ** 2)
        i = np.unravel_index(int(np.argmax(mean)), mean.shape)
        return CX[i], CY[i], RR[i], float(mean[i])

    sx, sy = float(seed_mm[0]), float(seed_mm[1])
    best = score_grid(
        np.arange(sx - search_mm, sx + search_mm + 0.1, 6.0),
        np.arange(sy - search_mm, sy + search_mm + 0.1, 6.0),
        np.arange(r_nominal + r_range[0], r_nominal + r_range[1] + 0.1, 4.0),
    )
    best = score_grid(
        np.arange(best[0] - 6, best[0] + 6.1, 1.5),
        np.arange(best[1] - 6, best[1] + 6.1, 1.5),
        np.arange(best[2] - 4, best[2] + 4.1, 1.0),
    )
    if best[3] <= 0:
        return None
    cx, cy, r = best[:3]
    centre = np.array([cx, cy])
    result = None
    for search_px in (8.0, 4.0):  # two refinement passes, tightening the band
        uv, n = _outline(cam, np.array(centre[0]), np.array(centre[1]), np.array(r), z_edge, theta)
        offs = np.arange(-search_px, search_px + 0.01, 0.5)
        line = uv[:, None, :] + offs[None, :, None] * n[:, None, :]
        prof = _polar_score(ef, line, np.repeat(n[:, None, :], len(offs), axis=1), False)
        k = np.argmax(prof, axis=1)
        strength = prof[np.arange(N_SAMPLES), k]
        kk = np.clip(k, 1, len(offs) - 2)
        a, b_, c = (prof[np.arange(N_SAMPLES), kk + d] for d in (-1, 0, 1))
        sub = np.where(np.abs(a - 2 * b_ + c) > 1e-6, 0.5 * (a - c) / (a - 2 * b_ + c + 1e-12), 0)
        edge = uv + (offs[kk] + 0.5 * np.clip(sub, -1, 1))[:, None] * n
        inside = (edge[:, 0] >= 0) & (edge[:, 0] < w) & (edge[:, 1] >= 0) & (edge[:, 1] < h)
        occluded = ~inside | (_sample(occ_f, uv) >= 0.5)
        good = ~occluded & (
            strength > max(1.0, 0.25 * np.median(strength[~occluded]) if (~occluded).any() else 1.0)
        )
        if good.sum() < 12:
            return None
        P = cam.backproject(edge[good], z_edge)[:, :2]
        c_new, r_new, res = fit_circle_robust(P)
        sig = max(1.5, 1.4826 * float(np.median(np.abs(res))))
        inl_sub = np.abs(res) < 2.5 * sig
        if inl_sub.sum() >= 12:
            c_new, r_new, res2 = fit_circle_robust(P[inl_sub])
        centre, r = c_new, r_new
        inlier = np.zeros(N_SAMPLES, bool)
        inlier[np.flatnonzero(good)[inl_sub]] = True
        # covariance of (cx, cy, r) from the geometric fit on the inliers
        Pi = P[inl_sub]
        d = np.linalg.norm(Pi - centre, axis=1)
        u = (Pi - centre) / d[:, None]
        J = np.c_[-u, -np.ones(len(Pi))]
        resid = d - r
        s2 = max(float(np.mean(resid**2)), 1.0)
        cov = np.linalg.pinv(J.T @ J) * s2
        edge_out = np.where(good[:, None], edge, np.nan)
        vis = float((~occluded).mean())
        result = PizzaFit(
            centre.copy(),
            float(r),
            cam.circle_px(centre, r, z_edge, 120),
            edge_out,
            inlier,
            occluded,
            vis,
            float(inlier.sum()) / max(1, int((~occluded).sum())),
            float(np.sqrt(np.mean(resid**2))),
            cov,
            best[3],
        )
    return result


def sauce_seed(hsv: np.ndarray, workspace: np.ndarray, min_area_px: int = 3000):
    """Centroid and equivalent radius of the largest tomato-red region in the workspace."""
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sauce = (((hh <= 12) | (hh >= 172)) & (ss >= 90) & (vv >= 40)).astype(np.uint8) * 255
    sauce &= workspace
    sauce = cv2.morphologyEx(
        sauce, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    n, _, st, cen = cv2.connectedComponentsWithStats(sauce)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[k, cv2.CC_STAT_AREA] < min_area_px:
        return None
    return cen[k], float(np.sqrt(st[k, cv2.CC_STAT_AREA] / np.pi))


def fit_pizza_uncalibrated(lab: np.ndarray, seed_px, r_sauce_px: float, occlusion: np.ndarray):
    """Pixel-only fallback: polar DP outline + ellipse fit. Returns (ellipse, points) or None."""
    pts, strength, _ = F.polar_boundary(
        lab, seed_px, 0.9 * r_sauce_px, 1.6 * r_sauce_px, occluded=occlusion
    )
    good = strength > max(8.0, 0.4 * float(np.median(strength)))
    if good.sum() < 20:
        return None
    return cv2.fitEllipse(pts[good].astype(np.float32)), pts[good]
