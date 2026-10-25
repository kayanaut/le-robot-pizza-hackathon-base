"""Low-level image features shared by calibration and detection."""

from dataclasses import dataclass

import cv2
import numpy as np

# ------------------------------------------------------------------ colour normalisation


@dataclass
class ColourNorm:
    """Per-channel gains that map the white table to neutral grey 200.

    The camera runs auto exposure and auto white balance, so raw colours drift with the
    light and with what is in view. Every colour rule downstream works on frames scaled
    so the white table reads (200, 200, 200): that removes both brightness and tint drift.
    """

    gains: np.ndarray  # BGR multipliers
    white_bgr: np.ndarray  # raw median of the reference pixels (smoothed)
    n_pixels: int
    ok: bool  # reference usable (enough pixels, not black)
    clipped: float = 0.0  # share of reference pixels saturated in every channel

    def apply(self, img: np.ndarray) -> np.ndarray:
        return cv2.convertScaleAbs(img.astype(np.float32) * self.gains.astype(np.float32))


def colour_norm(
    img: np.ndarray,
    ref_mask: np.ndarray | None,
    previous: "ColourNorm | None" = None,
    alpha: float = 0.4,
) -> ColourNorm:
    """Measure the white reference inside ref_mask (uint8) and smooth it over frames.

    Smoothing only damps sensor noise: a change of more than 10 % (lights switched, auto
    exposure jumped) resets it, so a new lighting state never inherits stale gains.
    A saturated reference is still used (gains <= 1) and reported via `clipped`.
    """
    if ref_mask is None or not ref_mask.any():
        return ColourNorm(np.ones(3), np.full(3, 200.0), 0, False)
    px = img[ref_mask > 0].reshape(-1, 3).astype(np.float32)
    clipped = float(np.mean((px >= 250).all(axis=1)))
    lum = px.sum(axis=1)
    # brightest half, low saturation: the table itself, not cables, hands or shadows on it
    bright = px[lum >= np.percentile(lum, 50)]
    sat = (bright.max(axis=1) - bright.min(axis=1)) / (bright.max(axis=1) + 1e-3)
    clean = bright[sat <= np.percentile(sat, 70) + 1e-6]
    white = np.median(clean, axis=0) if len(clean) else np.median(bright, axis=0)
    ok = bool(len(clean) > 200 and white.min() > 8)
    if not ok:
        return ColourNorm(np.ones(3), white, len(clean), False, clipped)
    if (
        previous is not None
        and previous.ok
        and np.max(np.abs(white - previous.white_bgr) / np.maximum(previous.white_bgr, 1)) < 0.10
    ):
        white = (1 - alpha) * previous.white_bgr + alpha * white
    return ColourNorm(200.0 / np.maximum(white, 1.0), white, len(clean), True, clipped)


# ------------------------------------------------------------------ tape crosses


def cross_response(gray: np.ndarray, arm: int = 6, gap: int = 2) -> np.ndarray:
    """Matched filter for a dark '+' on light tape: corners minus strokes (positive = cross)."""
    k = 2 * arm + 1
    stroke = np.zeros((k, k), np.float32)
    stroke[arm, :] = 1
    stroke[:, arm] = 1
    stroke /= stroke.sum()
    corner = np.zeros((k, k), np.float32)
    for sy in (slice(0, arm - gap), slice(arm + gap + 1, None)):
        for sx in (slice(0, arm - gap), slice(arm + gap + 1, None)):
            corner[sy, sx] = 1
    corner /= corner.sum()
    g = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    return cv2.filter2D(g, -1, corner - stroke)


def _parabolic(a: float, b: float, c: float) -> float:
    d = a - 2 * b + c
    return 0.5 * (a - c) / d if d != 0 else 0.0


def find_cross(
    gray: np.ndarray, hint, search: int = 10, response: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Sub-pixel centre of the tape cross nearest to `hint`, and its matched-filter strength."""
    R = cross_response(gray) if response is None else response
    x0, y0 = int(round(hint[0])), int(round(hint[1]))
    ys, xs = (
        slice(max(0, y0 - search), y0 + search + 1),
        slice(max(0, x0 - search), x0 + search + 1),
    )
    win = R[ys, xs]
    iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)
    dx = _parabolic(*win[iy, ix - 1 : ix + 2]) if 0 < ix < win.shape[1] - 1 else 0.0
    dy = _parabolic(*win[iy - 1 : iy + 2, ix]) if 0 < iy < win.shape[0] - 1 else 0.0
    return np.array([xs.start + ix + dx, ys.start + iy + dy]), float(win[iy, ix])


# ------------------------------------------------------------------ straight edges


def edge_points_along(
    gray: np.ndarray,
    p0,
    p1,
    polarity: int = 0,
    halfwidth: float = 12.0,
    step: float = 3.0,
    skip=(),
    min_grad: float = 8.0,
) -> np.ndarray:
    """Edge points of a straight boundary near the segment p0->p1.

    Samples the segment every `step` px and searches along its normal n = (-d_v, d_u)
    for the strongest intensity step of the requested polarity (+1: brighter along n).
    """
    g = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 0)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    length = np.linalg.norm(p1 - p0)
    d = (p1 - p0) / length
    n = np.array([-d[1], d[0]])
    offs = np.arange(-halfwidth, halfwidth + 0.5, 0.5)
    pts = []
    for t in np.arange(0, length, step):
        frac = t / length
        if any(a <= frac <= b for a, b in skip):
            continue
        c = p0 + t * d
        line = c + offs[:, None] * n
        prof = cv2.remap(
            g,
            line[:, 0].astype(np.float32)[None],
            line[:, 1].astype(np.float32)[None],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )[0]
        grad = np.gradient(prof) / 0.5
        score = grad * polarity if polarity else np.abs(grad)
        i = int(np.argmax(score[2:-2])) + 2
        if score[i] < min_grad:
            continue
        o = offs[i] + 0.5 * _parabolic(score[i - 1], score[i], score[i + 1])
        pts.append(c + o * n)
    return np.array(pts).reshape(-1, 2)


# ------------------------------------------------------------------ round boundary


def polar_boundary(
    lab: np.ndarray,
    centre,
    r_min: float,
    r_max: float,
    n_ang: int = 360,
    n_rad: int = 160,
    max_step: int = 2,
    smooth_cost: float = 1.5,
    occluded: np.ndarray | None = None,
):
    """Closed boundary around `centre` where the image turns from bright/grey to darker/coloured.

    Unwraps the image into (angle, radius), scores every radius for "inside brighter and
    less coloured than outside", then picks one radius per angle with dynamic programming
    so neighbouring angles move by at most `max_step` bins. Returns boundary points (n_ang,2),
    per-angle edge strength and the angles. Occluded pixels (uint8 mask) score zero.
    """
    rs = np.linspace(r_min, r_max, n_rad)
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    X = (centre[0] + np.outer(np.cos(ang), rs)).astype(np.float32)
    Y = (centre[1] + np.outer(np.sin(ang), rs)).astype(np.float32)

    def unwrap(ch):
        return cv2.remap(ch, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    Lp = unwrap(lab[..., 0])
    Cp = np.hypot(unwrap(lab[..., 1] - 128), unwrap(lab[..., 2] - 128))
    w = max(2, int(round(4 / (rs[1] - rs[0]))))

    def inside_outside(a):
        c = np.cumsum(np.pad(a, ((0, 0), (w, w)), mode="edge"), axis=1)
        return (c[:, w:-w] - c[:, : -2 * w]) / w, (c[:, 2 * w :] - c[:, w:-w]) / w

    Li, Lo = inside_outside(Lp)
    Ci, Co = inside_outside(Cp)
    E = np.maximum(0, Li - Lo) + 0.5 * np.maximum(0, Co - Ci)
    if occluded is not None:
        E[unwrap(occluded.astype(np.float32)) > 0.5] = 0
    # circular DP: run over three laps and keep the middle one
    E3 = np.vstack([E, E, E])
    cost = E3[0].copy()
    back = np.zeros(E3.shape, np.int32)
    idx = np.arange(n_rad)
    for i in range(1, len(E3)):
        best = np.full(n_rad, -1e18)
        arg = np.zeros(n_rad, np.int32)
        for o in range(-max_step, max_step + 1):
            src = idx - o
            valid = (src >= 0) & (src < n_rad)
            val = np.full(n_rad, -1e18)
            val[valid] = cost[src[valid]] - smooth_cost * abs(o)
            m = val > best
            best[m] = val[m]
            arg[m] = src[m]
        cost = best + E3[i]
        back[i] = arg
    path = np.zeros(len(E3), np.int32)
    path[-1] = int(np.argmax(cost))
    for i in range(len(E3) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    sel = path[n_ang : 2 * n_ang]
    r = rs[sel]
    pts = np.c_[centre[0] + r * np.cos(ang), centre[1] + r * np.sin(ang)]
    return pts, E[np.arange(n_ang), sel], ang


def local_std(gray: np.ndarray, k: int = 7) -> np.ndarray:
    g = gray.astype(np.float32)
    m = cv2.blur(g, (k, k))
    return np.sqrt(np.maximum(cv2.blur(g * g, (k, k)) - m * m, 0))
