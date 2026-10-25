"""Register the SO-101 base frame to the table frame from hand-guided fingertip touches.

    uv run python robot/register.py LOG.jsonl FRAME.png --crosses R L1 R1 [--hints '{"L1":[591,281]}']

LOG comes from joint_logger.py while the fingertips (gripper closed, pointing down) are held on
tape crosses in the order given by --crosses. Cross positions come from the camera frame (the
calibrated table frame). Writes robot/registration.json with robot_T_table and the checks that
validate the kinematic model: all touches must come out at the same height (flat table) and the
distances between touches must match the camera's.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kinematics import ARM_JOINTS, SO101  # noqa: E402

from pizza_vision import config  # noqa: E402
from pizza_vision import features as F  # noqa: E402
from pizza_vision.calibration import Calibration  # noqa: E402

OUT = Path(__file__).with_name("registration.json")


def still_segments(rows, max_speed=3.0, min_s=1.2):
    """Runs where the main joints move slower than max_speed deg/s for at least min_s."""
    t = np.array([r["t"] for r in rows])
    Q = np.array([[r[n] for n in ARM_JOINTS] for r in rows])
    speed = np.r_[np.inf, np.linalg.norm(np.diff(Q[:, :4], axis=0), axis=1) / np.diff(t)]
    still = speed < max_speed
    segs, i = [], 0
    while i < len(rows):
        if still[i]:
            j = i
            while j + 1 < len(rows) and still[j + 1]:
                j += 1
            if t[j] - t[i] >= min_s:
                segs.append({"t0": float(t[i]), "t1": float(t[j]),
                             "q": np.median(Q[i:j + 1], axis=0)})
            i = j + 1
        else:
            i += 1
    return segs, Q[0]


def fit_rigid_2d(table_xy, robot_xy):
    """robot = R @ table + t (Kabsch in 2D)."""
    A, B = np.asarray(table_xy, float), np.asarray(robot_xy, float)
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("frame")
    ap.add_argument("--crosses", nargs="+", default=["R", "L1", "R1"])
    ap.add_argument("--hints", default="{}", help='pixel hints for crosses not in station.toml')
    a = ap.parse_args()
    cfg = config.load()
    cal = Calibration.load(cfg.calibration_file)
    cam = cal.camera
    gray = cv2.cvtColor(cv2.imread(a.frame), cv2.COLOR_BGR2GRAY)
    hints = {k: m.px_hint for k, m in cfg.marks.items()} | {k: tuple(v) for k, v in json.loads(a.hints).items()}
    table = {}
    for name in a.crosses:
        px, strength = F.find_cross(gray, hints[name], search=25)
        if strength < 20:
            raise SystemExit(f"cross {name} not found near {hints[name]} (strength {strength:.0f})")
        table[name] = cam.backproject(px[None], 0.0)[0, :2]
        print(f"cross {name:3s} px {px.round(1)}  table mm {table[name].round(1)}  strength {strength:.0f}")

    rows = [json.loads(line) for line in Path(a.log).read_text().splitlines() if line.strip()]
    segs, q_rest = still_segments(rows)
    k = SO101()
    touch = [s for s in segs if np.max(np.abs(s["q"][:4] - q_rest[:4])) > 8.0]   # not the rest pose
    print(f"{len(rows)} samples, {len(segs)} still periods, {len(touch)} away from rest")
    for s in touch:
        s["tip"] = k.tip(s["q"]) * 1000
        s["down"] = float(np.degrees(np.arccos(np.clip(-k.approach(s["q"])[2], -1, 1))))
        print(f"  {s['t0'] - rows[0]['t']:6.1f}-{s['t1'] - rows[0]['t']:5.1f} s  tip mm {s['tip'].round(1)}"
              f"  gripper {s['down']:.0f} deg from vertical  q {s['q'].round(1)}")
    if len(touch) < len(a.crosses):
        raise SystemExit(f"need {len(a.crosses)} touches, found {len(touch)}: hold each one still ~2 s")
    # touches in time order; if there are extra still periods, keep the subset that fits best
    best = None
    for combo in itertools.combinations(range(len(touch)), len(a.crosses)):
        P = np.array([touch[i]["tip"] for i in combo])
        T = np.array([table[n] for n in a.crosses])
        R, t = fit_rigid_2d(T, P[:, :2])
        res = np.linalg.norm((T @ R.T + t) - P[:, :2], axis=1)
        score = np.sqrt(np.mean(res ** 2)) + np.std(P[:, 2])
        if best is None or score < best[0]:
            best = (score, combo, R, t, res, P)
    _, combo, R, t, res, P = best
    z_table = float(np.mean(P[:, 2]))
    yaw = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    names = list(a.crosses)
    dist = []
    for (i, n1), (j, n2) in itertools.combinations(enumerate(names), 2):
        dist.append({"pair": f"{n1}-{n2}", "camera_mm": round(float(np.linalg.norm(table[n1] - table[n2])), 1),
                     "robot_mm": round(float(np.linalg.norm(P[i, :2] - P[j, :2])), 1)})
    # robot base origin and pan axis in the table frame
    Rinv = R.T
    base_in_table = (Rinv @ (np.zeros(2) - t)).tolist()
    pan_in_table = (Rinv @ (np.array([38.8, 0.0]) - t)).tolist()
    reg = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "robot_T_table": {"R": R.round(6).tolist(), "t_mm": t.round(2).tolist(),
                             "yaw_deg": round(yaw, 2), "z_table_mm": round(z_table, 1)},
           "note": "robot_xy = R @ table_xy + t_mm; robot_z = table_z + z_table_mm (fingertip TCP)",
           "base_origin_table_mm": np.round(base_in_table, 1).tolist(),
           "pan_axis_table_mm": np.round(pan_in_table, 1).tolist(),
           "touches": {n: {"table_mm": table[n].round(1).tolist(), "robot_mm": P[i].round(1).tolist(),
                           "xy_residual_mm": round(float(res[i]), 1),
                           "joints_deg": touch[combo[i]]["q"].round(2).tolist()}
                       for i, n in enumerate(names)},
           "checks": {"xy_rms_mm": round(float(np.sqrt(np.mean(res ** 2))), 1),
                      "touch_height_spread_mm": round(float(np.ptp(P[:, 2])), 1),
                      "distances": dist},
           "calibration_status": cal.status}
    OUT.write_text(json.dumps(reg, indent=1))
    print(json.dumps({k: reg[k] for k in ("robot_T_table", "base_origin_table_mm", "pan_axis_table_mm", "checks")}, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
