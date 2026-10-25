"""SEMI-SYNTHETIC topping frames: real slices cut out of the trays, pasted on the pizza at the
placement targets and on the kraft sheet (a "dropped" piece), at known table positions.

Exercises the piece detector's colour rules, size limits and pizza/table/tray location logic
while nothing may be placed by the robot. No shadow, no overlap with sauce texture: results
are reported separately from real-frame results (docs/TESTING.md).

    uv run python tools/make_piece_composites.py BACKGROUND.png [--out DIR]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pizza_vision import config
from pizza_vision.calibration import Calibration

# slice centres and radii in the reference frame (px), picked by eye on fully visible slices
SOURCES = {"salami": ((499, 380), 19), "cucumber": ((861, 270), 15), "mushrooms": ((872, 358), 17)}
# where to paste (table mm): pizza targets of the static scene + a drop on the kraft sheet
PLACES = {
    "centre": (8, -169),
    "top": (8, -94),
    "bottom": (8, -244),
    "left": (-67, -169),
    "right": (83, -169),
    "dropped_on_sheet": (110, -330),
}


def disc(img, centre, r):
    x, y = centre
    patch = img[y - r - 2 : y + r + 3, x - r - 2 : x + r + 3].copy()
    m = np.zeros(patch.shape[:2], np.float32)
    cv2.circle(m, (r + 2, r + 2), r, 1.0, -1)
    return patch, cv2.GaussianBlur(m, (5, 5), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("background")
    ap.add_argument("--out", default="testdata/frames/semisynthetic_pieces")
    a = ap.parse_args()
    cam = Calibration.load(config.load().calibration_file).camera
    bg = cv2.imread(a.background)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "note": "SEMI-SYNTHETIC: real slices from the trays pasted on a real frame",
        "background": a.background,
        "frames": {},
    }
    for k, (c, r) in SOURCES.items():
        patch0, m0 = disc(bg, c, r)
        src_scale = cam.mm_per_px(np.array([c], float), 25.0).mean()  # tray contents height
        for place, (x, y) in PLACES.items():
            z = 15.0 if place != "dropped_on_sheet" else 3.0
            uv = cam.project(np.array([[x, y, z]]))[0]
            # keep the physical size: the destination may be nearer to or farther from the camera
            s = src_scale / cam.mm_per_px(uv[None], z).mean()
            patch = cv2.resize(patch0, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            m = cv2.resize(m0, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_LINEAR)
            img = bg.copy()
            h, w = patch.shape[:2]
            x0, y0 = int(round(uv[0])) - w // 2, int(round(uv[1])) - h // 2
            roi = img[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
            img[y0 : y0 + h, x0 : x0 + w] = (
                roi * (1 - m[..., None]) + patch * m[..., None]
            ).astype(np.uint8)
            name = f"{k}__{place}.png"
            cv2.imwrite(str(out / name), img)
            manifest["frames"][name] = {
                "ingredient": k,
                "place": place,
                "expected_location": "table" if place == "dropped_on_sheet" else "pizza",
                "table_mm": [x, y, z],
                "px": np.round(uv, 1).tolist(),
            }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {len(manifest['frames'])} composites to {out}")


if __name__ == "__main__":
    main()
