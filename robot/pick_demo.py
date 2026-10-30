"""Camera-guided ingredient pick with the SO-101 follower: a slow, supervised demo.

Run with the LeRobot venv while `pizza-vision live` is serving observations (3 fps is enough):

    PY=~/Desktop/pizza_hackathon/projects/le-robot-default/lerobot/.venv/bin/python
    $PY robot/pick_demo.py --dry-run                     # plan + checks only, nothing moves
    $PY robot/pick_demo.py --mode hover-check            # visit the hover points at safe height
    $PY robot/pick_demo.py                               # cheese (default) on the centre
    $PY robot/pick_demo.py --ingredient salami           # one salami slice on the left target

Pick phases: targets from the camera -> MiniCPM gate (nothing over the workspace, the tray
holds the ingredient, plan valid) -> sync servo goals, connect (torque on, arm holds) -> unfold
-> touch the bare kraft gently to measure the real fingertip height -> hover over the tray ->
descend to grasp depth (real fingertip held there), close, lift -> straight over the pizza:
wrist frame, open + shake, close, wrist frame (release check; one deeper retry from there if
nothing was held) -> rest -> torque off -> the overhead camera measures what is new at the
target (episode label); the detector and MiniCPM give second opinions.
Per-ingredient grip, depths and label are in PROFILES.
Every pose is checked with forward kinematics before it runs (links above the table, joint
limits, workspace). While moving, a joint lagging its command trips the safety: the arm
holds, retreats upward and returns to rest. Creating robot/STOP does the same.

Every real run is recorded as an episode under robot/trials/ (see trial_recorder.py),
including failures and aborted runs, with the MiniCPM calls (vlm_checks.py) in vlm/.
"""

import argparse
import fcntl
import json
import signal
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from so101_kinematics import ARM_JOINTS, SO101  # noqa: E402
from trial_recorder import TrialRecorder  # noqa: E402
from vlm_checks import (changed_mm2, latest_wrist, mm_per_px_at, new_cheese_mm2, overhead,  # noqa: E402
                        plain_surface, px_to_table, release_change, tray_mask,
                        table_to_px, target_patch, wrist_similarity)

VISION = "http://127.0.0.1:8765"
PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A7A057301-if00"
STOP = HERE / "STOP"
HZ = 30.0
JOINT_SPEED = 35.0          # deg/s, large moves (25 until 10:28; 45 made the elbow lag 16 deg: trip)
LINE_SPEED = 25.0           # mm/s, straight fingertip lines near the table
PROBE_SPEED = 8.0           # mm/s, touch-down probe
TRACK_LIMIT = 18.0          # deg, any joint lagging this much trips the safety (15 at 25 deg/s)
CONTACT_GAP = 1.2           # mm the real fingertip lags its command beyond free motion = contact
GRIP_CLOSED = 2.0
LIMIT_MARGIN = -0.5         # deg: URDF limits (+rounding); the calibrated servo ranges are wider
LINK_CLEARANCE = 25.0       # mm above the table for every joint origin except the fingertip
Z_PROBE_START = 60.0
PROBE_PLAUSIBLE = (-12.0, 6.0)   # mm: every good probe found the table at -6.0..-2.9 (25 Oct)
Z_TRANSIT = 60.0            # mm: lowest fingertip height for moves between tray and pizza
GRASP_ATTEMPTS = 2
LIFT_CHECK_MM = 20.0        # lift this much, then check the wrist view: did the container come along?
LIFTED_SIMILARITY = 0.88    # wrist frames at depth vs +20 mm: tray lifted 0.935, normal 0.65-0.78
TRAY_NUDGED_MM, TRAY_GONE_MM = 15.0, 60.0   # tray centre moved: success -> partial / failure
HOLD_GAIN, HOLD_MAX = 0.1, 10.0          # integral correction while holding still (per tick, deg)
SETTINGS = {k: v for k, v in dict(globals()).items() if k.isupper() and isinstance(v, (int, float))}

# Heights in mm above the probed table. label: how the overhead before/after patches at the
# target are scored ("white": new pale pixels = shredded cheese; "change": any colour change =
# a slice), with the success / partial thresholds in mm2.
PROFILES = {
    "cheese": {"task": "Pick shredded cheese from the cheese tray and drop it on the pizza.",
               "grip_open": 35.0,          # partly open is enough to take shreds
               "z_hover": 70.0, "z_grasp": 4.0, "retry_deeper": 6.0,   # 12 mm took a few strands
               "z_drop": 75.0, "pick_offset": (0.0, 0.0), "drop": "centre",
               "label": "white", "success_mm2": 100.0, "trace_mm2": 15.0,
               # empty run 0 mm2, one shred ~160, a small clump ~210
               "patch_half_px": (70, 55)},
    "salami": {"task": "Pick a salami slice from the salami tray and place it on the pizza.",
               "grip_open": 30.0,          # narrow: 45 spanned to the tray wall
               "z_hover": 50.0, "z_grasp": 1.0, "retry_deeper": 0.0,   # press onto the slices, pinch
               "retry_at_centre": True,    # 3 mm deeper pushed the tray 26 mm (run 061348)
               "z_drop": 35.0,             # low: the slice should land flat
               # the tray centre is 326 mm from the pan axis (25-30 deg tilt); 30 mm toward the
               # robot needs 6-18 deg; checked to stay inside the tray outline
               # 30 mm toward the robot put the fingers at the tray wall: they pinched the
               # paper and carried the whole tray onto the pizza (run 060429)
               "pick_offset": (0.0, 12.0), "drop": "left",
               "label": "change", "success_mm2": 600.0, "trace_mm2": 150.0,   # a slice ~1500 mm2
               "patch_half_px": (95, 80)},
    "mushrooms": {"task": "Pick a mushroom slice from the mushroom tray and place it on the pizza.",
                  "grip_open": 30.0, "z_hover": 50.0,
                  "z_grasp": 2.0,           # slices ~5 mm thick, piled: pinch near the bottom
                  "retry_deeper": 0.0, "retry_at_centre": True,
                  "z_drop": 40.0,           # low, so the slice does not bounce off
                  "pick_offset": (0.0, 0.0), "toward_robot_mm": 12.0,   # tray ~330 mm from the pan axis
                  "drop": "right",          # nearest target to the mushroom tray
                  # a slice ~800 mm2, of which ~500 differs clearly from kraft/sauce (median dE 36)
                  "label": "change", "success_mm2": 250.0, "trace_mm2": 60.0,
                  "patch_half_px": (95, 80)},
    "cucumber": {"task": "Pick a cucumber slice from the cucumber tray and place it on the pizza.",
                 "grip_open": 35.0,        # 50 reached the tray wall and lifted the tray (run 104309)
                 "z_hover": 60.0, "z_grasp": 5.0,   # 3 mm pinched the tray bottom (lifted it twice), 8 mm closed above the slices
                 "retry_deeper": 0.0, "retry_at_centre": True,
                 "z_drop": 40.0, "pick_offset": (0.0, 0.0),
                 "drop": "right",          # the tray is ~213 mm from the pan axis: no tilt needed
                 "label": "change", "success_mm2": 300.0, "trace_mm2": 60.0,   # a slice ~700-900 mm2
                 "patch_half_px": (95, 80)},
}


class Trip(Exception):
    pass


# ------------------------------------------------------------------ frames and camera


class Frames:
    """table mm <-> robot base_link m, from robot/registration.json."""

    def __init__(self, reg: dict):
        T = reg["robot_T_table"]
        self.R = np.array(T["R"], float)
        self.t = np.array(T["t_mm"], float)
        self.z0 = float(T.get("z_table_mm", 0.0))

    def to_robot(self, p_table_mm) -> np.ndarray:
        p = np.asarray(p_table_mm, float)
        return np.r_[self.R @ p[:2] + self.t, p[2] + self.z0] / 1000.0

    def to_table(self, p_robot_m) -> np.ndarray:
        p = np.asarray(p_robot_m, float) * 1000.0
        return np.r_[self.R.T @ (p[:2] - self.t), p[2] - self.z0]


def vision(path="/observation.json"):
    with urllib.request.urlopen(VISION + path, timeout=3) as r:
        return json.loads(r.read())


def vision_median(ingredient: str, n=4):
    """Median detector measurements over a few observations (single frames are noisy): cheese
    area on the pizza, or the number of pieces of the ingredient lying on the pizza."""
    on, tr, ctr = [], [], []
    last = None
    for _ in range(n * 6):
        o = vision()
        if last is None or o["frame_id"] != last:
            last = o["frame_id"]
            tray = next(t for t in o["trays"] if t["ingredient"] == ingredient)
            v = o.get("cheese_on_pizza_mm2") if ingredient == "cheese" else \
                sum(1 for p in o.get("pieces", []) if p["ingredient"] == ingredient and p["location"] == "pizza")
            if v is not None:
                on.append(v)
            if tray.get("content_mm2") is not None:
                tr.append(tray["content_mm2"])
            if tray["status"] == "ok" and tray.get("centre"):
                ctr.append(tray["centre"]["table_mm"][:2])
            if len(on) >= n:
                break
        time.sleep(0.15)
    return {"on_pizza": float(np.median(on)) if on else None,
            "unit": "mm2" if ingredient == "cheese" else "pieces",
            "tray_content_mm2": float(np.median(tr)) if tr else None,
            "tray_centre_mm": np.median(ctr, axis=0).round(1).tolist() if ctr else None, "n": len(on)}


def median_pick_point(ingredient: str, n: int = 5) -> np.ndarray:
    """Median of the tray's pick point over n frames. Refuses an unsteady detection: one
    frame's point jitters ~18 mm, and after the trays were moved a strip of pale masking tape
    on the table was labelled "cucumber" in some frames (10:19)."""
    pts, last, seen = [], None, 0
    for _ in range(n * 8):
        if seen >= n:
            break
        o = vision()
        if o["frame_id"] != last:
            last, seen = o["frame_id"], seen + 1
            t = next(x for x in o["trays"] if x["ingredient"] == ingredient)
            if t["status"] in ("ok", "partially_occluded") and t["pick_point"]:
                pts.append(t["pick_point"]["table_mm"][:2])
        time.sleep(0.1)
    if len(pts) < 3:
        raise Trip(f"{ingredient} tray seen in only {len(pts)} of {seen} frames (use --pick-at to give it)")
    pts = np.array(pts, float)
    med = np.median(pts, axis=0)
    spread = float(np.max(np.linalg.norm(pts - med, axis=1)))
    if spread > 25.0:
        raise Trip(f"{ingredient} tray detection jumps {spread:.0f} mm between frames (mislabel?): "
                   "use --pick-at to give it")
    return med


def go_rest():
    """Arm back to rest from wherever it holds or lies, then torque off (no episode)."""
    lock = open(HERE / ".arm.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pl = Planner(Frames(json.loads((HERE / "registration.json").read_text())))
    arm = Arm(False, pl, None)
    q0 = arm.connect()
    rest = np.array(json.loads((HERE / "rest_q.json").read_text())["q"])
    print(f"holding {q0.round(1).tolist()}", flush=True)
    try:
        if np.max(np.abs(q0[:4] - rest[:4])) > 3.0:
            for w in recovery_path(pl, q0, rest):
                arm.move_joints(w, speed=20.0)
            arm.move_joints(rest[:5], grip=rest[5], speed=20.0)
            arm.settle(0.5)
        arm.disconnect()
        print("at rest, torque off", flush=True)
    except Trip as e:
        print(f"could not reach rest ({e}); holding - support the arm, then cut power", flush=True)


def recovery_path(pl, q_now, rest) -> list:
    """From a pose away from rest (e.g. the arm left lying on the table, 25 Oct 10:28) back to
    rest: shoulder_lift to its rest angle first, then a joint move. Simulated before it runs:
    the fingertip may not dip below where it starts and every link stays 25 mm up."""
    way = [np.asarray(q_now[:5], float), np.r_[q_now[0], rest[1], q_now[2:5]], np.asarray(rest[:5], float)]
    z_start = pl.tip_table(way[0])[2]
    for a, b in zip(way, way[1:]):
        for s in np.linspace(0, 1, 40):
            q = (1 - s) * a + s * b
            _, origins = pl.k.fk(q)
            zs = [pl.f.to_table(o)[2] for o in origins]
            if zs[-1] < min(z_start, 5.0) - 1.5 or min(zs[2:-1]) < LINK_CLEARANCE:
                raise Trip(f"arm is away from rest and the fold-back path is not clear "
                           f"(fingertip {zs[-1]:.0f} mm, lowest link {min(zs[2:-1]):.0f} mm): fold it by hand")
    return way[1:]


def choose_probe(pl, frames, tray: dict, tray_pick, virtual_pizza: bool, exclude=()):
    """A free, plain table spot right next to the ingredient's tray for the touch-down probe:
    the table height is then measured where the grasp happens (operator's request, 25 Oct).
    Candidates ring the tray, toward the robot first; each must be clear of trays, pieces and
    the pizza, look plain in the overhead frame, and be reachable pointing down."""
    o, img = overhead()
    if tray.get("polygon_px"):
        poly = px_to_table(tray["polygon_px"])
        c = poly.mean(axis=0)
        r = float(np.max(np.linalg.norm(poly - c, axis=1)))
    else:                                         # operator-given tray (--pick-at): assume 60 mm radius
        c, r = np.asarray(tray_pick, float), 60.0
    pan_xy = frames.to_table([0.0388, 0.0, 0.0])[:2]
    d0 = (pan_xy - c) / np.linalg.norm(pan_xy - c)
    # nearest to the tray and toward the robot first; slices spilled over the tray edge and the
    # far side out of pointing-down reach rule out many spots (mushroom tray, 10:26)
    cands = sorted(((gap + 0.4 * abs(ang), ang, gap) for ang in range(-180, 180, 25)
                    for gap in (30.0, 50.0, 75.0, 100.0)))
    rejected = []
    for _, ang, gap in cands:
        a = np.radians(ang)
        d = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ d0
        cand = c + d * (r + gap)
        ok, why = plain_surface(img, o, cand, avoid_pizza=not virtual_pizza)
        if ok and any(np.linalg.norm(cand - np.asarray(x)) < 40.0 for x in exclude):
            ok, why = False, "next to a spot where the probe hit something"
        if ok:                                    # one solve each, pan pointed at the spot
            hi, lo = pl.f.to_robot([*cand, Z_PROBE_START]), pl.f.to_robot([*cand, -10.0])
            pan = -np.degrees(np.arctan2(hi[1], hi[0] - 0.0388))
            q_hi, pe, ae = pl.k.ik(hi, [pan, -10, 30, 70, -82.0])
            q_lo, pe2, ae2 = pl.k.ik(lo, q_hi)
            try:
                pl.check_pose(q_hi, 40.0, "probe start")
                pl.check_pose(q_lo, -20.0, "probe end")
                reach = max(pe, pe2) < 0.002 and max(ae, ae2) < 15
            except Trip as e:
                reach, why = False, str(e)
            if reach:
                return cand, {"spot": cand.round(1).tolist(), "why": f"{why}, {ang:+d} deg / {gap:.0f} mm "
                              f"from the tray edge", "tried": len(rejected) + 1, "rejected": rejected[:12]}
            if "Trip" not in why:
                why = f"reach: tilt {max(ae, ae2):.0f} deg"
        rejected.append({"spot": cand.round(1).tolist(), "why": why})
    # nothing free right by the tray (trays wedged between the pizza and other trays): the free,
    # plain, reachable spot nearest to it anywhere on the table (the table height varied only
    # -6..-3 mm across the table on 25 Oct)
    grid = sorted(((float(np.linalg.norm(np.array([x, y]) - c)), x, y)
                   for x in range(-250, 251, 25) for y in range(-150, 76, 25)))
    for dist, x, y in grid:
        cand = np.array([float(x), float(y)])
        if any(np.linalg.norm(cand - np.asarray(e)) < 40.0 for e in exclude):
            continue
        # stricter here: away from the tray there are cables and tape (a 5 mm cable would still
        # read as a plausible table); bare kraft reads 6-13
        ok, why = plain_surface(img, o, cand, avoid_pizza=not virtual_pizza, max_spread=15.0)
        if not ok:
            continue
        hi, lo = pl.f.to_robot([*cand, Z_PROBE_START]), pl.f.to_robot([*cand, -10.0])
        pan = -np.degrees(np.arctan2(hi[1], hi[0] - 0.0388))
        q_hi, pe, ae = pl.k.ik(hi, [pan, -10, 30, 70, -82.0])
        q_lo, pe2, ae2 = pl.k.ik(lo, q_hi)
        try:
            pl.check_pose(q_hi, 40.0, "probe start")
            pl.check_pose(q_lo, -20.0, "probe end")
        except Trip:
            continue
        if max(pe, pe2) < 0.002 and max(ae, ae2) < 15:
            return cand, {"spot": cand.round(1).tolist(), "why": f"{why}; nothing free by the tray, nearest free "
                          f"spot {dist:.0f} mm from its centre", "rejected": rejected[:12]}
    raise Trip("no free, reachable spot for the probe anywhere on the table")


# ------------------------------------------------------------------ planning


class Planner:
    def __init__(self, frames: Frames):
        self.k = SO101()
        self.f = frames
        self.lo = np.array([self.k.limits_deg[n][0] + LIMIT_MARGIN for n in ARM_JOINTS])
        self.hi = np.array([self.k.limits_deg[n][1] - LIMIT_MARGIN for n in ARM_JOINTS])

    def tip_table(self, q):
        return self.f.to_table(self.k.tip(np.asarray(q, float)[:5]))

    def ik(self, p_table_mm, q_seed, max_tilt=10.0):
        """Fingertip at a table point, gripper pointing down (tilted if out of reach)."""
        target = self.f.to_robot(p_table_mm)
        best = None
        # seeds also pointing the pan at the target: from the probe pose (pan +64) the solver got
        # stuck at joint limits for the cucumber tray (pan -76)
        pan = -np.degrees(np.arctan2(target[1], target[0] - 0.0388))
        seeds = [q_seed, [q_seed[0], -10, 30, 70, q_seed[4]], [q_seed[0], 20, -10, 80, q_seed[4]],
                 [pan, -10, 30, 70, q_seed[4]], [pan, 20, -10, 80, q_seed[4]]]
        for s in seeds:
            for w in (0.05, 0.02, 0.005):     # allow more tilt only when needed
                q, pe, ae = self.k.ik(target, s, w_approach=w)
                if best is None or (pe, ae) < (best[1], best[2]):
                    best = (q, pe, ae)
                if pe < 0.002 and ae <= max_tilt:
                    return q, pe * 1000, ae
        return best[0], best[1] * 1000, best[2]

    def ik_next(self, p_table_mm, q_prev):
        """Next point along a line: warm start from the previous solution (one solve), the full
        seed search only if that misses. The full search tried all 9 seeds/weights at every
        2 mm when the pose needed > 10 deg tilt (salami tray): 30 s per line."""
        q, pe, ae = self.k.ik(self.f.to_robot(p_table_mm), q_prev, w_approach=0.02)
        if pe < 0.002:
            return q, pe * 1000, ae
        return self.ik(p_table_mm, q_prev)

    def check_pose(self, q, tip_floor_mm, what) -> None:
        q = np.asarray(q, float)
        if np.any(q[:4] < self.lo[:4]) or np.any(q[:4] > self.hi[:4]):
            raise Trip(f"{what}: joint limit {np.round(q, 1)}")
        _, origins = self.k.fk(q)
        zs = [self.f.to_table(o)[2] for o in origins[2:-1]]     # links above the base plate
        if min(zs) < LINK_CLEARANCE:
            raise Trip(f"{what}: a link would be {min(zs):.0f} mm above the table")
        tip = self.f.to_table(origins[-1])
        if tip[2] < tip_floor_mm:
            raise Trip(f"{what}: fingertip would be at {tip[2]:.0f} mm (floor {tip_floor_mm:.0f})")
        if not (-300 <= tip[0] <= 330 and -300 <= tip[1] <= 140):
            raise Trip(f"{what}: fingertip {tip.round(0)} outside the workspace")

    def check_path(self, q_from, q_to, tip_floor_mm, what, n=25) -> None:
        for s in np.linspace(0, 1, n):
            self.check_pose((1 - s) * np.asarray(q_from) + s * np.asarray(q_to), tip_floor_mm, what)


def min_jerk(s):
    return s ** 3 * (10 - 15 * s + 6 * s * s)


# ------------------------------------------------------------------ execution


class Arm:
    def __init__(self, dry: bool, planner: Planner, rec: TrialRecorder | None):
        self.dry = dry
        self.pl = planner
        self.rec = rec
        self.robot = None
        self.q_cmd = None
        self.grip_cmd = None
        self.off = np.zeros(5)                 # integral correction: friction / gravity droop

    def connect(self):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        robot = SO101Follower(SO101FollowerConfig(port=PORT, id="pizza_follower", max_relative_target=8.0))
        bus = robot.bus
        # stale goals: torque-on drives every servo to its stored goal, so goal := present first
        bus.connect()
        present = bus.sync_read("Present_Position", normalize=False, num_retry=3)
        lo = bus.sync_read("Min_Position_Limit", normalize=False, num_retry=3)
        hi = bus.sync_read("Max_Position_Limit", normalize=False, num_retry=3)
        bus.sync_write("Goal_Position", {m: min(max(present[m], lo[m]), hi[m]) for m in bus.motors},
                       normalize=False)
        bus.disable_torque(num_retry=3)
        bus.disconnect(disable_torque=False)
        robot.connect()                       # configures the motors, then torque on: holds still
        self.robot = robot
        q = self.read()
        self.q_cmd, self.grip_cmd = q[:5].copy(), float(q[5])
        return q

    def read(self) -> np.ndarray:
        if self.dry:
            return np.r_[self.q_cmd, self.grip_cmd]
        pos = self.robot.bus.sync_read("Present_Position", num_retry=3)
        return np.array([pos[n] for n in ARM_JOINTS] + [pos["gripper"]])

    def send(self, q5, grip):
        """q5 is the target; the servos get target + the integral correction."""
        self.q_cmd, self.grip_cmd = np.asarray(q5, float), float(grip)
        if self.dry:
            return
        act = {f"{n}.pos": float(v) for n, v in zip(ARM_JOINTS, self.q_cmd + self.off)}
        act["gripper.pos"] = self.grip_cmd
        self.robot.send_action(act)

    def track(self) -> np.ndarray | None:
        """Check the arm follows its command and record the sample; returns the present joints."""
        if self.dry:
            return None
        q = self.read()
        if self.rec is not None:
            self.rec.joint(self.q_cmd + self.off, q, self.grip_cmd, self.pl.tip_table(self.q_cmd),
                           self.pl.tip_table(q), target=self.q_cmd)
        lag = np.abs(q[:5] - self.q_cmd)
        lag[4] = 0.0                                   # wrist_roll is not loaded
        if lag.max() > TRACK_LIMIT:
            raise Trip(f"tracking error {lag.round(1).tolist()} deg")
        return q

    def tick(self):
        if not self.dry:
            time.sleep(1.0 / HZ)
        if STOP.exists():
            raise Trip("STOP file")

    def release_hold(self):
        """Drop the hold correction before moving: it compensates friction in the direction the
        joint last came from and makes it stick when the motion goes the other way (run
        20261025-051528: the elbow stayed put for 0.8 s, read as a false contact). After a hold
        the joints sit on target, so this causes no jump."""
        self.off[:] = 0.0

    def move_joints(self, q_to, grip=None, speed=JOINT_SPEED):
        """Min-jerk joint move. A gripper-only move keeps the hold correction (the arm stays put)."""
        if np.max(np.abs(np.asarray(q_to) - self.q_cmd)) > 0.5:
            self.release_hold()
        q_from = self.q_cmd.copy()
        g_from = self.grip_cmd
        g_to = g_from if grip is None else float(grip)
        span = max(np.max(np.abs(np.asarray(q_to) - q_from)) / speed, abs(g_to - g_from) / 80.0, 0.6)
        n = int(np.ceil(span * HZ))
        for i in range(1, n + 1):
            s = min_jerk(i / n)
            self.send(q_from + s * (np.asarray(q_to) - q_from), g_from + s * (g_to - g_from))
            self.track()
            self.tick()

    def settle(self, seconds):
        """Hold the target; the integral term removes steady errors (the pan stopped 7 deg short
        of its goal in the hover check: friction, low servo P gain)."""
        for _ in range(int(seconds * HZ)):
            q = self.track()
            if q is not None:
                err = self.q_cmd[:4] - q[:4]
                self.off[:4] = np.clip(self.off[:4] + HOLD_GAIN * err * (np.abs(err) > 0.3), -HOLD_MAX, HOLD_MAX)
                self.send(self.q_cmd, self.grip_cmd)
            self.tick()

    def reach_depth(self, tol_mm=1.5, timeout=2.0) -> float:
        """Hold until the real fingertip (FK of the encoders) is within tol_mm of the target
        height: the soft servos sag or lag by several mm under load. Returns the real height."""
        if self.dry:
            return float(self.pl.tip_table(self.q_cmd)[2])
        z_target = self.pl.tip_table(self.q_cmd)[2]
        t_end = time.time() + timeout
        while True:
            self.settle(1.0 / HZ * 3)
            z_real = float(self.pl.tip_table(self.read())[2])
            if abs(z_real - z_target) <= tol_mm or time.time() > t_end:
                return z_real

    def disconnect(self):
        if self.robot is not None and not self.dry:
            self.robot.disconnect()           # torque off: only call this at rest


def line(pl: Planner, arm: Arm, p_from, p_to, speed=LINE_SPEED, tip_floor=10.0, contact_watch=False):
    """Straight fingertip line in table mm at constant speed; returns (contact, last table point).

    IK is solved every 2 mm before moving and checked; the joints are then streamed at the
    control rate with a short ramp, so the commanded fingertip moves continuously. With
    contact_watch, contact = the real fingertip (forward kinematics of the encoders) lags its
    command by CONTACT_GAP more than in free motion for 4 samples in a row. The servos are soft
    (P=16): pressing on the table does not stall the joints, the lag just grows steadily
    (run 20261025-051640: 0.2 mm free, rising to 2.6 mm over 10 mm of push). The returned
    point is where the lag started rising. The watch arms once the command is 8 mm down; the
    free-motion lag is measured between 3 and 8 mm, when the joints are already moving (a
    start from rest lags by the servo deadband).
    """
    p_from, p_to = np.asarray(p_from, float), np.asarray(p_to, float)
    L = float(np.linalg.norm(p_to - p_from))
    n = max(2, int(np.ceil(L / 2.0)) + 1)
    pts = [p_from + (p_to - p_from) * i / (n - 1) for i in range(n)]
    qs, q = [], arm.q_cmd.copy()
    for p in pts:
        q, pe, _ = pl.ik_next(p, q)
        if pe > 3.0:
            raise Trip(f"IK miss {pe:.1f} mm at {p.round(0)}")
        pl.check_pose(q, tip_floor, f"line point {p.round(0)}")
        qs.append(q.copy())
    qs = np.array(qs)
    arm.release_hold()
    if np.max(np.abs(qs[0] - arm.q_cmd)) > 1.0:          # get onto the line first
        arm.move_joints(qs[0])
    ramp = min(0.5, L / speed / 3) if L > 0 else 0.0
    T = L / speed + ramp
    steps = max(1, int(np.ceil(T * HZ)))
    hist = []
    for i in range(1, steps + 1):
        t = i / HZ
        # trapezoid: accelerate over `ramp`, cruise, decelerate over `ramp`
        if t < ramp:
            d = 0.5 * speed / ramp * t * t
        elif t > T - ramp:
            d = L - 0.5 * speed / ramp * (T - t) ** 2
        else:
            d = speed * (t - ramp / 2)
        u = np.clip(d / L, 0, 1) * (n - 1) if L > 0 else n - 1
        j = min(int(u), n - 2)
        f = u - j
        arm.send((1 - f) * qs[j] + f * qs[j + 1], arm.grip_cmd)
        qp = arm.track()
        if contact_watch and qp is not None:
            z_cmd = pl.tip_table(arm.q_cmd)[2]
            z_real = pl.tip_table(qp)[2]
            hist.append((z_cmd, z_real, qp[:5].copy()))
            down = p_from[2] - z_cmd
            free = [r - c for c, r, _ in hist if 3.0 <= p_from[2] - c <= 8.0]
            if down > 8.0 and len(free) >= 5:
                base = float(np.median(free))
                gaps = [r - c - base for c, r, _ in hist]
                if len(gaps) >= 4 and min(gaps[-4:]) > CONTACT_GAP:
                    arm.send(qp[:5], arm.grip_cmd)     # stop where it is
                    k = len(gaps) - 1                  # back to where the lag started rising
                    while k > 0 and gaps[k - 1] > 0.5:
                        k -= 1
                    return True, pl.tip_table(hist[max(k - 1, 0)][2])
        arm.tick()
    return False, p_to


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mode", choices=["pick", "hover-check", "rest"], default="pick",
                    help="rest: only bring the arm back to rest (checked fold-back) and switch torque off")
    ap.add_argument("--ingredient", choices=sorted(PROFILES), default="cheese")
    ap.add_argument("--drop", default=None, help="placement target name (default: per ingredient)")
    ap.add_argument("--probe", default="auto", help="table x,y mm for the touch-down probe, or 'auto': a "
                                                     "free plain spot next to the ingredient's tray")
    ap.add_argument("--note", default="", help="free text stored with the episode")
    ap.add_argument("--no-vlm", action="store_true", help="skip the MiniCPM checks")
    ap.add_argument("--pick-at", default=None, help="x,y table mm: pick here instead of the camera's "
                                                     "tray pick point (a tray the detector misses)")
    ap.add_argument("--virtual-pizza", action="store_true",
                    help="place on the pizza's last known position (robot/virtual_pizza.json), e.g. with "
                         "the pizza off the table; the detector's pizza is ignored")
    a = ap.parse_args()
    # one run at a time: on 25 Oct 10:28 a second batch started while a run was returning to
    # rest; their serial traffic collided, torque went off and the arm dropped onto the table
    if a.mode == "rest":
        go_rest()
        return
    lock = open(HERE / ".arm.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another pick_demo run holds the arm (robot/.arm.lock): not starting")
    P = PROFILES[a.ingredient]
    a.drop = a.drop or P["drop"]
    ing = a.ingredient

    STOP.unlink(missing_ok=True)
    reg = json.loads((HERE / "registration.json").read_text())
    frames = Frames(reg)
    pl = Planner(frames)
    rec = None if a.dry_run else TrialRecorder(
        f"{ing}_pick" if a.mode == "pick" else "hover_check", P["task"], {**SETTINGS, "profile": P},
        code=Path(__file__))

    def say(msg, **info):
        print(time.strftime("%H:%M:%S"), msg, flush=True)
        if rec is not None:
            rec.event("msg", text=msg, **info)

    def phase(name, **info):
        print(time.strftime("%H:%M:%S"), name, flush=True)
        if rec is not None:
            rec.set_phase(name, **info)

    arm = Arm(a.dry_run, pl, rec)
    vlm = None
    if not a.no_vlm:
        try:
            from vlm_checks import VLM
            vlm = VLM(rec.dir if rec is not None else None)
        except Exception as e:                     # no key / no network: the demo runs without
            print(f"MiniCPM checks off: {e}", flush=True)
    outcome, reason, extra = "failure", None, {"note": a.note, "registration": reg, "vlm_enabled": vlm is not None}
    stop_requested = {"hit": False}

    def on_signal(*_):
        STOP.touch()
        stop_requested["hit"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    q_rest = q_up = g_rest = None
    gate_stop = False
    try:
        # ---- targets from the camera
        obs = vision()
        if obs["lighting"]["status"] != "ok" or obs["calibration"].get("camera_moved"):
            raise Trip(f"camera not ready: {obs['lighting']['status']}, moved={obs['calibration'].get('camera_moved')}")
        tray = next(t for t in obs["trays"] if t["ingredient"] == ing)
        if a.pick_at is None and (tray["status"] not in ("ok", "partially_occluded") or tray["pick_point"] is None):
            raise Trip(f"{ing} tray not seen: {tray['status']} {tray.get('reason')}")
        if a.virtual_pizza:
            vp = json.loads((HERE / "virtual_pizza.json").read_text())
            if a.drop not in vp["targets_table_mm"]:
                raise Trip(f"virtual pizza has no target {a.drop}")
            t_mm = vp["targets_table_mm"][a.drop]
            target = {"name": a.drop, "valid": True, "table_mm": t_mm, "px": table_to_px(t_mm).round(1).tolist(),
                      "virtual": True}
            extra["virtual_pizza"] = vp
        else:
            target = next(t for t in obs["targets"] if t["name"] == a.drop)
        if not target["valid"]:
            raise Trip(f"target {a.drop} not available: {target['reason']}")
        if a.pick_at is not None:                 # operator-given: the detector misses this tray
            tray_pick = np.array([float(v) for v in a.pick_at.split(",")])
            extra["pick_source"] = "operator (--pick-at)"
        else:
            tray_pick = median_pick_point(ing)
            extra["pick_source"] = "camera (median of 5 frames)"
        offset = np.asarray(P["pick_offset"], float)
        if P.get("toward_robot_mm"):              # toward the pan axis: less tilt at the reach limit
            pan_xy = frames.to_table([0.0388, 0.0, 0.0])[:2]
            offset = offset + P["toward_robot_mm"] * (pan_xy - tray_pick) / np.linalg.norm(pan_xy - tray_pick)
        cheese = tray_pick + offset
        if np.any(offset) and tray.get("polygon_px") and a.pick_at is None:   # must stay inside the tray
            inside = cv2.pointPolygonTest(np.asarray(tray["polygon_px"], np.float32),
                                          tuple(float(v) for v in table_to_px([*cheese, 0.0])), True)
            if inside < 8:
                say(f"shifted pick point is {inside:.0f} px from the tray edge: using the camera's pick point")
                cheese = np.array(tray["pick_point"]["table_mm"][:2])
        drop = np.array(target["table_mm"][:2])
        if a.probe == "auto":                     # measure the table height where the grasp happens
            probe, probe_log = choose_probe(pl, frames, tray, tray_pick, a.virtual_pizza)
            extra["probe_choice"] = probe_log
            say(f"probe spot {probe.round(0)} mm: {probe_log['why']}")
        else:
            probe = np.array([float(v) for v in a.probe.split(",")])
        before = vision_median(ing) if not a.dry_run else {}
        extra.update({"ingredient": ing,
                      "targets_table_mm": {"pick": cheese.tolist(), "drop": drop.tolist(), "probe": probe.tolist(),
                                           "drop_name": a.drop},
                      "vision_before": before, "observation_at_start": obs})
        say(f"{ing} pick point {cheese.round(1)} mm, drop '{a.drop}' {drop.round(1)} mm, probe {probe}")
        say(f"before: {before}")
        drop_px, patch_before = target["px"], None
        if vlm is not None:
            g = vlm.gate(f"next put {ing} on the {a.drop}", ing)
            extra["vlm_gate"] = g
            say(f"MiniCPM gate: pass={g['pass']} {g['problems'] or ''} "
                f"(tray read {[x['tray_says'] for x in g['answers']]})")
            if not g["pass"]:
                gate_stop = True
                raise Trip(f"MiniCPM gate: {'; '.join(g['problems'])}")
        if not a.dry_run:
            o_b, img_b = overhead()
            patch_before = target_patch(img_b, drop_px, P["patch_half_px"])

        if a.dry_run:
            rest = np.array(json.loads((HERE / "rest_q.json").read_text())["q"])
            arm.q_cmd, arm.grip_cmd = rest[:5].copy(), float(rest[5])
        else:
            q0 = arm.connect()
            say(f"connected, torque on, holding {q0.round(1).tolist()}")
            rest_std = np.array(json.loads((HERE / "rest_q.json").read_text())["q"])
            if np.max(np.abs(q0[:4] - rest_std[:4])) > 10.0:
                way = recovery_path(pl, q0, rest_std)
                phase("0_recover_to_rest")
                for w in way:
                    arm.move_joints(w, speed=20.0)
                arm.settle(0.5)
                say(f"recovered to rest from {q0.round(1).tolist()}")
        q_rest, g_rest = arm.q_cmd.copy(), arm.grip_cmd
        roll = q_rest[4]

        # ---- plan the high waypoints (checked before anything moves)
        q_probe_hi, pe, ae = pl.ik([*probe, Z_PROBE_START], np.r_[q_rest[0], -20, 40, 70, roll])
        q_cheese_hi, pe2, ae2 = pl.ik([*cheese, P["z_hover"]], q_probe_hi)
        z_over = max(P["z_drop"], Z_TRANSIT)      # travel high, then straight down to place
        q_drop, pe3, ae3 = pl.ik([*drop, z_over], q_cheese_hi, max_tilt=40.0)
        q_up = np.r_[q_probe_hi[0], q_probe_hi[1] - 25, q_probe_hi[2] + 10, q_probe_hi[3], roll]
        plan = {}
        for name, q, pe_, ae_ in [("probe_hover", q_probe_hi, pe, ae), ("tray_hover", q_cheese_hi, pe2, ae2),
                                  ("drop", q_drop, pe3, ae3)]:
            plan[name] = {"q": np.round(q, 2).tolist(), "ik_err_mm": round(pe_, 2), "tilt_deg": round(ae_, 1),
                          "tip_table_mm": pl.tip_table(q).round(1).tolist()}
            say(f"plan {name:12s} q {np.round(q, 1).tolist()}  ik err {pe_:.1f} mm, tilt {ae_:.0f} deg")
            if pe_ > 3.0:
                raise Trip(f"{name}: out of reach (IK miss {pe_:.0f} mm)")
        extra["plan"] = plan
        pl.check_path(q_rest, q_up, 40.0, "rest -> up")
        pl.check_path(q_up, q_probe_hi, 40.0, "up -> probe")
        pl.check_path(q_probe_hi, q_cheese_hi, 40.0, "probe -> tray")
        pl.check_path(q_cheese_hi, q_drop, 40.0, "tray -> drop")
        pl.check_path(q_drop, q_up, 40.0, "drop -> up")
        say("all planned segments clear the table and stay inside joint limits")

        phase("1_unfold")
        arm.move_joints(q_up)
        arm.move_joints(q_probe_hi, grip=GRIP_CLOSED)
        arm.settle(1.5)       # the probe needs a settled arm: 0.6 s gave false contacts 22-33 mm up

        if a.mode == "hover-check":
            for name, q in [("probe_hover", q_probe_hi), ("tray_hover", q_cheese_hi), ("drop_hover", q_drop)]:
                phase(f"hover_{name}")
                arm.move_joints(q)
                arm.settle(3.0)                       # frames are recorded meanwhile
            outcome, reason = "ok", "visited all hover points"
        else:
            phase("2_probe")
            probes = []
            for probe_try in (1, 2):
                contact, p = line(pl, arm, [*probe, Z_PROBE_START], [*probe, -15.0], speed=PROBE_SPEED,
                                  tip_floor=-20.0, contact_watch=True)
                if not arm.dry and not contact:
                    raise Trip("no contact 15 mm below the expected table: registration is off")
                z_contact = float(p[2]) if not arm.dry else 0.0
                probes.append(round(z_contact, 1))
                say(f"contact with the modelled fingertip at {z_contact:.1f} mm (table = 0)", z_contact=z_contact)
                if arm.dry or PROBE_PLAUSIBLE[0] <= z_contact <= PROBE_PLAUSIBLE[1]:
                    break
                # not the table: most likely a tray's paper rim (26 mm twice at one spot, 110623).
                # Back up and probe a fresh spot away from it.
                say(f"probe {probe_try}: {z_contact:.1f} mm is not plausible for this table "
                    f"({PROBE_PLAUSIBLE[0]:.0f}..{PROBE_PLAUSIBLE[1]:.0f}): something is there, trying another spot")
                line(pl, arm, pl.tip_table(arm.q_cmd), [*probe, Z_PROBE_START], tip_floor=-20.0)
                if probe_try == 2:
                    continue
                probe, probe_log = choose_probe(pl, frames, tray, tray_pick, a.virtual_pizza, exclude=[probe])
                extra["probe_choice_2"] = probe_log
                q_p2, _, _ = pl.ik([*probe, Z_PROBE_START], arm.q_cmd)
                pl.check_path(arm.q_cmd, q_p2, 40.0, "-> second probe spot")
                arm.move_joints(q_p2)
                arm.settle(1.5)
            else:
                raise Trip(f"probe twice implausible ({probes} mm): not measuring the table")
            extra["z_contact_mm"], extra["probe_attempts_mm"] = z_contact, probes
            frames.z0 += z_contact                   # table z = real fingertip height from here on
            line(pl, arm, [*probe, 0.0], [*probe, Z_PROBE_START], tip_floor=-5.0)

            transfers = []
            for attempt in range(1, GRASP_ATTEMPTS + 1):
                phase("3_hover_tray", attempt=attempt)
                if attempt > 1 and P.get("retry_at_centre"):
                    cheese = tray_pick                # another spot, same depth (not deeper)
                q_cheese_hi, _, _ = pl.ik([*cheese, P["z_hover"]], arm.q_cmd)
                pl.check_path(arm.q_cmd, q_cheese_hi, 40.0, "-> tray hover")
                arm.move_joints(q_cheese_hi, grip=P["grip_open"])
                arm.settle(0.6)

                phase("4_pick", attempt=attempt)
                z_grasp = P["z_grasp"] - P["retry_deeper"] * (attempt - 1)
                # no contact watch here: the table height is known from the probe, and releasing
                # the hold lets the arm sag ~4 mm and recover over 2 s, which the lag test read
                # as contact at 53-55 mm (run 20261025-052033). The soft servos press gently.
                floor = min(0.0, z_grasp - 5.0)
                contact, p = line(pl, arm, [*cheese, P["z_hover"]], [*cheese, z_grasp], tip_floor=floor)
                z_real = arm.reach_depth()
                say(f"at grasp depth: target {z_grasp:.0f} mm, real fingertip {z_real:.1f} mm above the table",
                    z_grasp_target=z_grasp, z_tip_real=z_real)
                arm.move_joints(arm.q_cmd, grip=GRIP_CLOSED, speed=JOINT_SPEED)
                arm.settle(0.5)
                z0 = max(p[2], z_grasp)
                if rec is not None:
                    # lift a little and look: the table should recede in the wrist view. If it
                    # does not, the fingers hold the container (run 060429 carried the salami
                    # tray onto the pizza): set it down, let go, stop.
                    w_depth = latest_wrist(rec.dir, time.time())
                    line(pl, arm, [*cheese, z0], [*cheese, z0 + LIFT_CHECK_MM], tip_floor=floor)
                    arm.settle(0.4)
                    w_lift = latest_wrist(rec.dir, time.time())
                    # no wrist frame (camera busy or unplugged; run 100307 crashed here): no check
                    sim = wrist_similarity(w_depth, w_lift) if w_depth is not None and w_lift is not None else None
                    say(f"lift check: wrist view similarity {sim:.2f}" if sim is not None else
                        "lift check skipped: no wrist frame", lift_similarity=sim)
                    if sim is not None and sim >= LIFTED_SIMILARITY:
                        line(pl, arm, [*cheese, z0 + LIFT_CHECK_MM], [*cheese, z0], tip_floor=floor)
                        arm.move_joints(arm.q_cmd, grip=P["grip_open"])
                        arm.settle(0.5)
                        line(pl, arm, [*cheese, z0], [*cheese, P["z_hover"]], tip_floor=floor)
                        raise Trip(f"the gripper lifted the {ing} tray (wrist view unchanged, {sim:.2f}): "
                                   "set it back down and let go")
                    z0 += LIFT_CHECK_MM
                line(pl, arm, [*cheese, z0], [*cheese, P["z_hover"]], tip_floor=floor)

                # straight from the tray to above the pizza; the grasp is judged there
                phase("5_drop", attempt=attempt)
                q_drop, _, _ = pl.ik([*drop, z_over], arm.q_cmd, max_tilt=40.0)
                pl.check_path(arm.q_cmd, q_drop, 40.0, "tray -> drop")
                arm.move_joints(q_drop)
                if P["z_drop"] < z_over:
                    line(pl, arm, [*drop, z_over], [*drop, P["z_drop"]], tip_floor=P["z_drop"] - 5)
                    q_drop = arm.q_cmd.copy()
                arm.settle(0.5)
                held_img = latest_wrist(rec.dir, time.time()) if rec is not None else None
                arm.move_joints(q_drop, grip=P["grip_open"])
                for d in (6, -6, 6, -6, 0):                     # small wrist shakes to release shreds
                    arm.move_joints(np.r_[q_drop[:4], q_drop[4] + d], speed=60.0)
                arm.move_joints(q_drop, grip=GRIP_CLOSED)       # same pose and fingers as before: compare
                arm.settle(0.4)
                g = {"attempt": attempt, "pick_table_mm": np.round(cheese, 1).tolist(),
                     "z_grasp_mm": z_grasp, "z_tip_real_mm": round(z_real, 1),
                     "grip_open": P["grip_open"], "held": None}
                after_img = latest_wrist(rec.dir, time.time()) if rec is not None else None
                if held_img is not None and after_img is not None:   # pixels always, MiniCPM if on
                    g.update(vlm.release(held_img, after_img, ing) if vlm is not None
                             else release_change(held_img, after_img))
                transfers.append(g)
                if P["z_drop"] < z_over:                    # back up before going anywhere
                    line(pl, arm, [*drop, P["z_drop"]], [*drop, z_over], tip_floor=P["z_drop"] - 5)
                say(f"release check {attempt}: held={g['held']} (change {g.get('change_fraction')}, "
                    f"MiniCPM held {g.get('model_held')})",
                    **{k: v for k, v in g.items() if k != "attempt"})
                if g["held"] is not False:              # delivered something, or can't tell: done
                    break
            extra["transfers"] = transfers
            arm.settle(0.3)
            outcome, reason = "completed", None
    except Trip as e:
        # a stop before the arm moved says nothing about the skill: keep it out of the failures
        outcome = "aborted" if stop_requested["hit"] else \
            "precheck_stop" if gate_stop or arm.robot is None else "failure"
        reason = str(e)
        say(f"SAFETY STOP: {e}")
    except Exception as e:                       # unexpected: still go back to rest and record
        # before the arm connected (e.g. a servo bus read error) it says nothing about the skill
        outcome = "precheck_stop" if arm.robot is None and not arm.dry else "failure"
        reason = f"{type(e).__name__}: {e}"
        say(f"ERROR: {reason}")
    finally:
        reached_rest = False
        try:
            if q_rest is not None and (arm.robot is not None or arm.dry):
                if rec is not None:
                    rec.set_phase("6_rest")
                print(time.strftime("%H:%M:%S"), "6 back to rest", flush=True)
                STOP.unlink(missing_ok=True)
                tip = pl.tip_table(arm.q_cmd)
                if tip[2] < 60:                           # first straight up, clear of trays
                    try:
                        line(pl, arm, tip, [tip[0], tip[1], 70.0], tip_floor=-30.0)
                    except Trip as e:
                        say(f"straight-up retreat failed ({e}); going via the up pose")
                if q_up is not None:
                    arm.move_joints(q_up)                 # checked against rest at planning time
                arm.move_joints(q_rest, grip=g_rest)
                arm.settle(0.5)
                reached_rest = True
        except Exception as e:                    # Trip, or the bus failing: record it either way
            say(f"could not reach rest ({type(e).__name__}: {e}); holding - support the arm, then cut power")
            outcome, reason = "failure", (reason or "") + f" | rest not reached: {type(e).__name__}: {e}"
        finally:
            if reached_rest or arm.robot is None:
                arm.disconnect()
                if arm.robot is not None:
                    say("torque off at rest")
    if rec is not None:
        if outcome == "completed":
            time.sleep(1.5)                               # let the camera see the result
            after = vision_median(ing)
            extra["vision_after"] = after
            gain = (after["on_pizza"] or 0) - (extra["vision_before"].get("on_pizza") or 0)
            extra["detector_gain"] = gain
            say(f"after: {after}  detector: {ing} on pizza {gain:+.0f} {after['unit']}")
            outcome, reason = "failure", "no overhead before/after frames"
            if patch_before is not None:
                o_a, img_a = overhead()
                patch_after = target_patch(img_a, drop_px, P["patch_half_px"])
                measure = new_cheese_mm2 if P["label"] == "white" else changed_mm2
                trays_px = tray_mask([o_b, o_a], img_a.shape, drop_px, P["patch_half_px"])
                mm2 = measure(patch_before, patch_after, mm_per_px_at(drop_px), exclude=trays_px)
                cv2.imwrite(str(rec.dir / "target_before.jpg"), patch_before)
                cv2.imwrite(str(rec.dir / "target_after.jpg"), patch_after)
                extra["delivered_mm2"] = mm2
                outcome, reason = ("success", None) if mm2 >= P["success_mm2"] else \
                    ("partial_success", f"only {mm2:.0f} mm2 new at the target") if mm2 >= P["trace_mm2"] else \
                    ("failure", f"nothing new at the target ({mm2:.0f} mm2)")
                c0, c1 = extra["vision_before"].get("tray_centre_mm"), after.get("tray_centre_mm")
                moved = None if c0 is None else (np.inf if c1 is None else float(np.hypot(*np.subtract(c1, c0))))
                extra["tray_moved_mm"] = moved
                if moved is not None and moved > TRAY_GONE_MM:      # carried off or gone (run 060429)
                    outcome, reason = "failure", (f"the {ing} tray moved {moved:.0f} mm or is gone: "
                                                  "the change at the target is not a clean placement")
                elif moved is not None and moved > TRAY_NUDGED_MM and outcome == "success":
                    outcome, reason = "partial_success", f"placed, but the {ing} tray was pushed {moved:.0f} mm"
                tr = extra.get("transfers", [])
                held = any(t.get("held") for t in tr)
                if tr and all(t.get("held") is False for t in tr) and outcome != "failure":
                    # the gripper was seen empty every time: the change at the target is something
                    # else (run 104942: the pizza was moved ~6 cm, labelled 11375 mm2 "success")
                    outcome, reason = "failure", (f"release check saw an empty gripper, but {mm2:.0f} mm2 changed "
                                                  "at the target (pizza moved, hand?)")
                    extra["needs_review"] = True
                else:
                    extra["needs_review"] = bool(outcome == "failure" and held)    # held, not at the target
                say(f"new {ing} at the '{a.drop}' target: {mm2:.0f} mm2 -> {outcome}"
                    f"{'  -> REVIEW (held but not at the target)' if extra['needs_review'] else ''}")
        elif outcome == "ok":
            pass
        d = rec.finish(outcome, reason, **extra)
        print(time.strftime("%H:%M:%S"), f"episode saved: {d}  outcome={outcome}  reason={reason}", flush=True)


if __name__ == "__main__":
    main()
