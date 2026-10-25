"""SEMI-SYNTHETIC arm-occlusion frames: the real arm, cut out of a real frame, pasted over
the pizza and the trays as if it were reaching there.

Only for exercising the occlusion logic while the arm must not move. The pasted arm has no
shadow, no perspective change and a perfect colour match, so results from these frames are
reported separately from real-frame results (docs/TESTING.md).

    uv run python tools/make_occlusion_composites.py BACKGROUND.png [--out DIR]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pizza_vision import config
from pizza_vision.calibration import Calibration

# where the gripper ends up, table frame mm (z = 60 mm above the table)
REACHES = {
    "pizza_centre": (10, -170),
    "pizza_left_edge": (-120, -165),
    "pizza_right_edge": (140, -170),
    "pizza_near_edge": (10, -290),
    "pizza_far_edge": (10, -50),
    "tray_cheese": (-165, -95),
    "tray_salami": (-170, -225),
    "tray_cucumber": (205, -45),
    "tray_mushrooms": (215, -175),
}


def cut_arm(img: np.ndarray):
    """Arm above the base in the reference frame: links (cyan), servos (dark), soft fingers."""
    x0, y0, x1, y1 = 600, 0, 740, 205
    crop = img[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    cyan = ((hsv[..., 0] >= 84) & (hsv[..., 0] <= 112) & (hsv[..., 1] >= 40)).astype(np.uint8) * 255
    alpha = cv2.morphologyEx(
        cyan, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    )
    n, lbl, st, _ = cv2.connectedComponentsWithStats(alpha)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    alpha = ((lbl == k) * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(alpha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    alpha = np.zeros_like(alpha)
    cv2.drawContours(alpha, cnts, -1, 255, -1)  # fill holes (servos)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    return crop, alpha


def paste(bg, arm, alpha, tip_px, base_px, scale=1.3):
    """Place the arm so the gripper is at tip_px and the arm points toward base_px."""
    arm = cv2.flip(arm, 0)  # gripper at the bottom
    alpha = cv2.flip(alpha, 0)
    h, w = arm.shape[:2]
    tip_local = np.array([w / 2, h - 3.0])
    d = np.asarray(base_px, float) - np.asarray(tip_px, float)
    ang = np.degrees(np.arctan2(d[0], -d[1]))  # rotate "up" onto tip->base
    M = cv2.getRotationMatrix2D(tuple(tip_local), -ang, scale)
    M[:, 2] += np.asarray(tip_px) - tip_local
    H, W = bg.shape[:2]
    warped = cv2.warpAffine(arm, M, (W, H))
    a = cv2.warpAffine(alpha, M, (W, H)).astype(np.float32)[..., None] / 255
    return (bg * (1 - a) + warped * a).astype(np.uint8), (a[..., 0] > 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("background")
    ap.add_argument("--out", default="testdata/frames/semisynthetic_occlusion")
    a = ap.parse_args()
    cfg = config.load()
    cam = Calibration.load(cfg.calibration_file).camera
    bg = cv2.imread(a.background)
    arm, alpha = cut_arm(bg)
    base_px = cam.project(np.array([[0.0, 60.0, 120.0]]))[0]  # above the robot base
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "note": "SEMI-SYNTHETIC: real arm pixels pasted on a real frame; no shadows",
        "background": a.background,
        "frames": {},
    }
    for name, (x, y) in REACHES.items():
        tip = cam.project(np.array([[x, y, 60.0]]))[0]
        comp, mask = paste(bg, arm, alpha, tip, base_px)
        p = out / f"{name}.png"
        cv2.imwrite(str(p), comp)
        manifest["frames"][p.name] = {
            "gripper_table_mm": [x, y, 60.0],
            "gripper_px": np.round(tip, 1).tolist(),
            "arm_area_px": int(mask.sum()),
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {len(REACHES)} composites to {out}")


if __name__ == "__main__":
    main()
