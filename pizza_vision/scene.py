"""Per-frame masks: workspace, colour reference, robot arm, and ingredient pixel types.

All colour rules expect a frame normalised by features.ColourNorm (white table = 200 grey).
Thresholds were measured on the station's own frames (see docs/TESTING.md, "colour model").
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import CameraModel


def table_rects_mask(cam: CameraModel, rects_mm, shape) -> np.ndarray:
    """uint8 mask of table-frame rectangles (x0, y0, x1, y1) as seen in the image."""
    m = np.zeros(shape[:2], np.uint8)
    for x0, y0, x1, y1 in rects_mm:
        n = 12  # sample the edges: lens distortion bends them slightly
        xs, ys = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
        poly = np.r_[
            np.c_[xs, np.full(n, y0)],
            np.c_[np.full(n, x1), ys],
            np.c_[xs[::-1], np.full(n, y1)],
            np.c_[np.full(n, x0), ys[::-1]],
        ]
        uv = cam.project(np.c_[poly, np.zeros(len(poly))])
        uv = uv[np.isfinite(uv).all(axis=1)]
        if len(uv) >= 3:
            cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 255)
    return m


@dataclass
class ArmMask:
    mask: np.ndarray  # uint8, cyan parts + nearby dark servos/cables, dilated
    core: np.ndarray  # uint8, cyan pixels only
    fraction_in_workspace: float
    bbox_px: tuple[int, int, int, int] | None  # x, y, w, h of the part inside the workspace
    tip_px: tuple[float, float] | None  # lowest-in-image arm pixel inside the workspace


def arm_mask(hsv: np.ndarray, workspace: np.ndarray, grow_px: int = 9) -> ArmMask:
    """The SO-101 is printed in saturated cyan: nothing else on the table has that colour."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cyan = ((h >= 84) & (h <= 108) & (s >= 90) & (v >= 15)).astype(np.uint8) * 255
    cyan = cv2.morphologyEx(
        cyan, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cyan)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 250
    core = (keep[lbl] * 255).astype(np.uint8)
    # black servos and cables sit next to the cyan parts: take dark pixels close to them
    near = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    dark = (v < 60).astype(np.uint8) * 255
    mask = core | (near & dark)
    mask = cv2.dilate(
        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1))
    )
    inside = mask & workspace
    frac = float(np.count_nonzero(inside)) / max(1, np.count_nonzero(workspace))
    bbox = tip = None
    if inside.any():
        ys, xs = np.nonzero(inside)
        bbox = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1))
        i = int(np.argmax(ys))
        tip = (float(xs[i]), float(ys[i]))
    return ArmMask(mask, core, float(frac), bbox, tip)


@dataclass
class PixelTypes:
    """Boolean maps of the distinctive pixel types (normalised frame)."""

    salami: np.ndarray  # magenta-red meat
    sauce: np.ndarray  # orange-red tomato
    green_dark: np.ndarray  # cucumber/zucchini skin
    pale_green: np.ndarray  # cucumber flesh
    pale_yellow: np.ndarray  # shredded cheese
    pale_beige: np.ndarray  # mushroom caps (and pizza crust!)
    dark_brown: np.ndarray  # mushroom gills
    textured: np.ndarray  # local detail: food, not paper/tape/table
    L: np.ndarray
    a: np.ndarray
    b: np.ndarray
    chroma: np.ndarray


def pixel_types(lab: np.ndarray, texture: np.ndarray) -> PixelTypes:
    L = lab[..., 0].astype(np.float32)
    a = lab[..., 1].astype(np.float32) - 128
    b = lab[..., 2].astype(np.float32) - 128
    chroma = np.sqrt(a * a + b * b)
    # hue angle tests without arctan: angle in (lo, hi) for a > 0 <=> a*tan(lo) < b < a*tan(hi)
    red = (chroma > 15) & (L > 25) & (a > 8)
    salami = red & (b > 0.0349 * a) & (b < 0.6494 * a) & (L < 175)  # 2..33 degrees
    sauce = red & (b >= 0.6494 * a) & (b < 1.7321 * a)  # 33..60 degrees
    green_dark = (L > 12) & (L < 95) & (a < -2.0) & (b > -4) & (b < 25)
    pale_green = (L > 140) & (a < -2.5) & (b > 1) & (b < 11.5)
    pale_yellow = (L > 135) & (a < 1.5) & (b >= 11.5) & (b < 26)
    pale_beige = (L > 135) & (a >= 0) & (a < 9) & (b > -2) & (b < 10.5)
    dark_brown = (L > 15) & (L < 120) & (a > 1.5) & (a < 14) & (b > 1) & (b < 20) & (chroma < 20)
    textured = texture > 9.0
    return PixelTypes(
        salami,
        sauce,
        green_dark,
        pale_green,
        pale_yellow,
        pale_beige,
        dark_brown,
        textured,
        L,
        a,
        b,
        chroma,
    )
