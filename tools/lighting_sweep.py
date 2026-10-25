"""Photometric stress test with real sensor frames.

Changes the overhead camera's exposure, gain and white balance through V4L2 while
`pizza-vision live` is running, saves frames for each condition through the server's
/snapshot endpoint, and always restores the exact previous camera settings.

    uv run python tools/lighting_sweep.py [--n 5] [--server http://127.0.0.1:8765]

This simulates global light changes (dimmer/brighter room, warmer/cooler lamps). It does
not reproduce local shadows; those need the hands-on protocol in docs/TESTING.md.
"""

import argparse
import json
import time
import urllib.request

from pizza_vision import camera as C
from pizza_vision import config

# name -> control values (applied on top of the saved settings)
CONDITIONS = {
    "auto": {},
    "exposure_x0.4": {"Auto Exposure": 1, "Exposure Time, Absolute": 63},
    "exposure_x0.2": {"Auto Exposure": 1, "Exposure Time, Absolute": 31},
    "exposure_x2": {"Auto Exposure": 1, "Exposure Time, Absolute": 314},
    "exposure_x4": {"Auto Exposure": 1, "Exposure Time, Absolute": 628},
    "wb_2800K_warm": {"White Balance, Automatic": 0, "White Balance Temperature": 2800},
    "wb_6500K_cool": {"White Balance, Automatic": 0, "White Balance Temperature": 6500},
    "gain_high_noisy": {"Gain": 80},
    "dim_and_warm": {
        "Auto Exposure": 1,
        "Exposure Time, Absolute": 63,
        "White Balance, Automatic": 0,
        "White Balance Temperature": 3000,
    },
    "low_contrast": {"Contrast": 18},
}


def snapshot(server: str, label: str) -> str:
    req = urllib.request.Request(f"{server}/snapshot?label={label}", method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())["saved"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--settle", type=float, default=3.0)
    a = ap.parse_args()
    dev = config.load().camera.device
    saved = C.snapshot_controls(dev)
    print("saved camera settings:", saved)
    try:
        for name, ctrl in CONDITIONS.items():
            C.apply_controls(dev, saved)
            C.apply_controls(dev, ctrl)
            time.sleep(a.settle)
            for _ in range(a.n):
                print(name, snapshot(a.server, f"lighting_{name}"))
                time.sleep(0.6)
    finally:
        C.apply_controls(dev, saved)
        now = C.snapshot_controls(dev)
        diff = {k: (saved[k], now.get(k)) for k in saved if now.get(k) != saved[k]}
        print("restored camera settings", "exactly" if not diff else f"EXCEPT {diff}")


if __name__ == "__main__":
    main()
