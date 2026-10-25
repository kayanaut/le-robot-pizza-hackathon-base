"""Ingredient trays and individual pieces.

Trays are found by what is in them: blobs of food-coloured, textured pixels outside the
pizza. Each blob gets a score per ingredient from the share of that ingredient's
distinctive pixels; one tray per ingredient is then chosen by optimal assignment, so a
noisy pixel classification still yields consistent labels, and a missing tray stays
missing instead of being filled with the best wrong blob.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import CameraModel
from .scene import PixelTypes

# Share of a full tray covered by its distinctive pixels (measured on the station frames);
# scores are divided by these so the four ingredients compete on equal terms.
EXPECTED_SHARE = {"salami": 0.70, "cucumber": 0.45, "cheese": 0.55, "mushrooms": 0.45}
MIN_SCORE = 0.30
TRAY_AREA_MM2 = (2000.0, 45000.0)
PIECE_DIAMETER_MM = {"salami": (32.0, 60.0), "cucumber": (22.0, 55.0), "mushrooms": (22.0, 70.0)}


@dataclass
class Tray:
    ingredient: str
    polygon_px: np.ndarray  # convex hull of the tray contents (M,2)
    centre_px: np.ndarray  # centroid of the hull
    pick_px: np.ndarray  # centre of mass of this ingredient's pixels in the tray
    area_mm2: float  # tray contents (convex hull)
    content_mm2: float  # visible ingredient pixels: a fill level, not a piece count
    score: float  # normalised share of distinctive pixels (1 = typical full tray)
    runner_up: tuple[str, float]  # best other ingredient for this blob
    occluded_frac: float  # share of the hull's surroundings covered by the arm


@dataclass
class Piece:
    ingredient: str
    centre_px: np.ndarray
    diameter_mm: float
    location: str  # "tray" | "pizza" | "table"
    confidence: float


def _class_maps(T: PixelTypes) -> dict[str, np.ndarray]:
    return {
        "salami": T.salami,
        "cucumber": T.pale_green | T.green_dark,
        "cheese": T.pale_yellow & T.textured,
        "mushrooms": T.pale_beige & T.textured,
    }


def _area_mm2(cam: CameraModel, contour: np.ndarray, z: float) -> float:
    P = cam.backproject(contour.reshape(-1, 2).astype(float), z)[:, :2]
    if not np.isfinite(P).all() or len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _class_blobs(m: np.ndarray, min_px: int = 150, join_px: int = 21) -> list[np.ndarray]:
    """Convex hulls of one ingredient's pixel clusters (pieces in one tray merge into one).

    Fragments closer than `join_px` are grouped first: shaded rims split a tray's contents
    into pieces that would each be too small to count as a tray.
    """
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    big = np.zeros(n, bool)
    big[1:] = st[1:, cv2.CC_STAT_AREA] >= min_px
    m = (big[lbl] * 255).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join_px, join_px))
    ng, glbl = cv2.connectedComponents(cv2.dilate(m, k))
    hulls = []
    for g in range(1, ng):
        ys, xs = np.nonzero((glbl == g) & (m > 0))
        if len(xs) >= 3:
            pts = np.c_[xs, ys].astype(np.int32)
            hulls.append(cv2.convexHull(pts).reshape(-1, 2))
    return hulls


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax0, ay0 = a.min(axis=0)
    ax1, ay1 = a.max(axis=0)
    bx0, by0 = b.min(axis=0)
    bx1, by1 = b.max(axis=0)
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def find_trays(
    T: PixelTypes,
    search: np.ndarray,
    arm: np.ndarray,
    cam: CameraModel,
    ingredients,
    z_content: float,
    previous_px: dict | None = None,
):
    """Returns ({ingredient: Tray}, candidates) for the trays visible in `search` (uint8).

    Clusters are found per ingredient, so two adjacent trays cannot fuse into one blob;
    clusters of different ingredients that cover the same tray (e.g. cucumber flesh that
    also passes the cheese colour rule) are merged before scoring. `previous_px` holds the
    last confirmed pick point per ingredient: candidates far from it score lower, so a
    tray does not jump to a look-alike blob for one bad frame.
    """
    maps = _class_maps(T)
    allowed = (search > 0) & (arm == 0)
    hulls = []
    for k in ingredients:
        hulls += _class_blobs((maps[k] & allowed).astype(np.uint8) * 255)
    groups: list[np.ndarray] = []  # merge overlapping hulls (same physical tray)
    for h in sorted(hulls, key=lambda p: -cv2.contourArea(p.astype(np.float32))):
        for i, g in enumerate(groups):
            if _bbox_iou(h, g) > 0.3:
                groups[i] = cv2.convexHull(np.vstack([g, h]).astype(np.float32)).reshape(-1, 2)
                break
        else:
            groups.append(h.astype(np.float32))
    H, W = search.shape
    cands = []
    for hull in groups:
        area = _area_mm2(cam, hull, z_content)
        if not TRAY_AREA_MM2[0] <= area <= TRAY_AREA_MM2[1]:
            continue
        x0, y0 = np.floor(hull.min(axis=0)).astype(int)
        x1, y1 = np.ceil(hull.max(axis=0)).astype(int)
        m = 16  # margin for the occlusion ring below
        ys = slice(max(0, y0 - m), min(H, y1 + m + 1))
        xs = slice(max(0, x0 - m), min(W, x1 + m + 1))
        region = np.zeros((ys.stop - ys.start, xs.stop - xs.start), np.uint8)
        cv2.fillPoly(region, [np.round(hull - [xs.start, ys.start]).astype(np.int32)], 1)
        region = region.astype(bool)
        tot = max(1, int((region & allowed[ys, xs]).sum()))
        scores = {
            k: float((maps[k][ys, xs] & region).sum()) / tot / EXPECTED_SHARE[k]
            for k in ingredients
        }
        ring = (
            cv2.dilate(
                region.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
            )
            > 0
        )
        occl = float((ring & (arm[ys, xs] > 0)).sum()) / max(1, int(ring.sum()))
        cands.append(
            {
                "region": region,
                "slices": (ys, xs),
                "hull": hull,
                "area_mm2": area,
                "scores": scores,
                "occluded_frac": occl,
            }
        )
    trays = {}
    if cands:
        S = np.array([[c["scores"][k] for k in ingredients] for c in cands])
        A = S.copy()  # assignment weights
        for j, k in enumerate(ingredients):
            if previous_px and k in previous_px:
                for i, c in enumerate(cands):
                    d = np.linalg.norm(c["hull"].mean(axis=0) - previous_px[k])
                    A[i, j] *= 0.5 + 0.5 * np.exp(-0.5 * (d / 60.0) ** 2)
        rows, cols = linear_sum_assignment(-A)
        for r, c in zip(rows, cols):
            if S[r, c] < MIN_SCORE:
                continue
            k = ingredients[c]
            cand = cands[r]
            ys, xs = cand["slices"]
            py, px = np.nonzero(maps[k][ys, xs] & cand["region"])
            pick = (
                np.array([px.mean() + xs.start, py.mean() + ys.start])
                if len(px)
                else cand["hull"].mean(axis=0)
            )
            others = sorted(((s, o) for o, s in cand["scores"].items() if o != k), reverse=True)
            m = cv2.moments(cand["hull"].astype(np.float32))
            centre = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]) if m["m00"] else pick
            s = cam.mm_per_px(pick[None], z_content)[0]
            trays[k] = Tray(
                k,
                cand["hull"].astype(float),
                centre,
                pick,
                cand["area_mm2"],
                float(len(px) * s[0] * s[1]),
                float(S[r, c]),
                (others[0][1], float(others[0][0])) if others else ("", 0.0),
                cand["occluded_frac"],
            )
    return trays, cands


def find_pieces(
    T: PixelTypes,
    search: np.ndarray,
    arm: np.ndarray,
    cam: CameraModel,
    pizza_inner: np.ndarray | None,
    pizza_outer: np.ndarray | None,
    tray_polygons: list[np.ndarray],
    z: float,
) -> list[Piece]:
    """Salami and cucumber discs and mushroom slices outside the trays: on the pizza (placed)
    or on the table/sheet (dropped).

    On the pizza only the inner sauce area (`pizza_inner`) is searched: the pale crust
    looks like mushroom. Pieces inside a tray are not reported one by one: overlapping
    slices merge into one blob there, so per-piece positions would be fiction (each tray
    reports a pick point and a fill level instead).
    """
    tray_mask = np.zeros(search.shape, np.uint8)
    for poly in tray_polygons:  # detected and held trays
        cv2.fillPoly(tray_mask, [np.round(poly).astype(np.int32)], 255)
    # slices on a tray's rim fall just outside the contents' hull: still "in the tray"
    tray_mask = cv2.dilate(tray_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    allowed = (search > 0) & (arm == 0)
    on_pizza = pizza_inner > 0 if pizza_inner is not None else np.zeros(search.shape, bool)
    if pizza_outer is not None:
        allowed &= ~((pizza_outer > 0) & ~on_pizza)  # the crust ring
    pieces = []
    # mushrooms: on the red sauce any pale beige blob counts (cap and gills); on the white
    # table it also needs gill texture and a little colour, which bare table lacks
    tinted = T.chroma > 3.0
    mush_off = T.pale_beige & T.textured & tinted
    rules = {
        "salami": T.salami,
        "cucumber": T.green_dark | T.pale_green,
        "mushrooms": np.where(on_pizza, T.pale_beige | (T.dark_brown & T.textured), mush_off),
    }
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k21 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    for k, m in rules.items():
        mask = (m & allowed).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k7)
        dmin, dmax = PIECE_DIAMETER_MM[k]
        n, lbl, st, cen = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < 60:
                continue
            x, y, bw, bh = st[i, :4]
            comp = lbl[y : y + bh, x : x + bw] == i
            cnts, _ = cv2.findContours(
                comp.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
                offset=(int(x), int(y)),
            )
            c = max(cnts, key=cv2.contourArea)
            area = _area_mm2(cam, c, z)
            d_eq = 2 * np.sqrt(area / np.pi)
            if d_eq < dmin:
                continue
            # one piece per blob unless the blob is much larger than a piece: then split at
            # distance-transform peaks (touching/overlapping slices)
            n_est = max(1, int(round(area / (np.pi * (0.5 * (dmin + dmax) / 2) ** 2))))
            centres = [cen[i]]
            if n_est > 1:
                dd = cv2.distanceTransform(np.pad(comp.astype(np.uint8), 1), cv2.DIST_L2, 5)[
                    1:-1, 1:-1
                ]
                peak = (dd == cv2.dilate(dd, k21)) & (dd > 0.5 * dd.max())
                ys, xs = np.nonzero(peak)
                if len(xs):
                    order = np.argsort(-dd[ys, xs])[:n_est]
                    centres = [np.array([xs[j] + x, ys[j] + y], float) for j in order]
            hull = cv2.convexHull(c)
            solidity = cv2.contourArea(c) / max(cv2.contourArea(hull), 1)
            for cc in centres:
                u, v = int(round(cc[0])), int(round(cc[1]))
                loc = "pizza" if on_pizza[v, u] else ("tray" if tray_mask[v, u] else "table")
                if loc == "tray":
                    continue
                conf = float(np.clip(0.4 + 0.6 * solidity, 0, 1)) * (0.7 if n_est > 1 else 1.0)
                pieces.append(
                    Piece(
                        k,
                        np.asarray(cc, float),
                        float(min(d_eq, dmax) if n_est == 1 else 0.5 * (dmin + dmax)),
                        loc,
                        round(conf, 2),
                    )
                )
    return pieces


def cheese_coverage_mm2(T: PixelTypes, region: np.ndarray, cam: CameraModel, z: float) -> float:
    """Area covered by shredded cheese inside `region` (uint8), in mm^2 (approximate)."""
    m = (T.pale_yellow & T.textured & (region > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ys, xs = np.nonzero(m)
    if not len(xs):
        return 0.0
    s = cam.mm_per_px(np.c_[xs.mean(), ys.mean()][None].reshape(1, 2), z)[0]
    return float(len(xs) * s[0] * s[1])
