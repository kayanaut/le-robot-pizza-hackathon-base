"""Re-aim the calibration after a small camera bump: refit only the camera rotation.

    uv run python tools/reaim_camera.py            # frames from the running live view
    uv run python tools/reaim_camera.py --dry-run  # report only

A bump turns the camera a little; its position, focal length and distortion stay. This
finds the two tape crosses near where the calibration expects them, refits the rotation about
the camera centre (3 parameters, 4 equations) and saves the calibration. The old one goes to
config/history/. A full `pizza-vision calibrate` is the better fix after a real re-mount; for a
bump, a fresh bootstrap fit is worse: on 25 Oct it changed the fixed R-F distance by 14 mm.
Restart `pizza-vision live` afterwards: it loads the calibration at start.
"""

import argparse
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pizza_vision import config  # noqa: E402
from pizza_vision import features as F  # noqa: E402
from pizza_vision.calibration import Calibration  # noqa: E402
from pizza_vision.geometry import CameraModel  # noqa: E402


def live_frame(url: str, n: int = 8) -> np.ndarray:
    frames, last = [], None
    while len(frames) < n:
        with urllib.request.urlopen(url + "/raw.jpg", timeout=3) as r:
            fid, body = r.headers.get("X-Frame-Id"), r.read()
        if fid != last:
            last = fid
            frames.append(cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR).astype(np.float32))
        time.sleep(0.1)
    return np.mean(frames, 0).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", default="http://127.0.0.1:8765")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = config.load()
    cal = Calibration.load(cfg.calibration_file)
    gray = cv2.cvtColor(live_frame(a.live), cv2.COLOR_BGR2GRAY)
    found, X = {}, {}
    for name, m in cal.marks.items():
        px, strength = F.find_cross(gray, m["px"], search=12)   # 25 latched onto the resting arm next to R
        print(f"cross {name}: calibrated px {np.round(m['px'], 1)}  now {np.round(px, 1)}  strength {strength:.0f}")
        if strength >= 25:
            found[name], X[name] = np.asarray(px, float), np.asarray(m["table_mm"], float)
    if len(found) < 2:
        raise SystemExit("need both crosses (is the arm or a hand covering one?)")
    c0 = cal.camera
    C, R0 = c0.centre, c0.R

    def model(w):
        R = cv2.Rodrigues(np.asarray(w, float))[0] @ R0
        return CameraModel(c0.f, c0.k1, cv2.Rodrigues(R)[0].ravel(), -R @ C, c0.width, c0.height, c0.cov, c0.pp)

    def res(w):
        m = model(w)
        return np.concatenate([m.project(X[k][None])[0] - found[k] for k in found])

    s = least_squares(res, np.zeros(3))
    deg = float(np.degrees(np.linalg.norm(s.x)))
    print(f"rotation change {deg:.2f} deg, residuals px {res(s.x).round(2).tolist()}")
    if a.dry_run:
        return
    stamp = time.strftime("%Y%m%d-%H%M")
    hist = ROOT / "config" / "history"
    hist.mkdir(exist_ok=True)
    shutil.copy(cfg.calibration_file, hist / f"{stamp}_before_reaim_calibration.json")
    cal.camera = model(s.x)
    for k in found:
        cal.marks[k]["px"] = found[k].round(2).tolist()
    cal.created = time.strftime("%Y-%m-%dT%H:%M:%S")
    cal.notes = cal.notes + [f"{cal.created}: re-aimed after a bump (tools/reaim_camera.py): rotation about the "
                             f"camera centre refitted to the crosses ({deg:.2f} deg)."]
    cal.save(cfg.calibration_file)
    print(f"saved {cfg.calibration_file} (old one in {hist}); restart pizza-vision live")


if __name__ == "__main__":
    main()
