"""One episode per robot trial, successful or not, for analysis now and training later.

    robot/trials/<id>_<kind>/
        meta.json          task, outcome + reason, phases reached, targets, registration,
                           camera measurements before/after, code checksum, settings
        joints.jsonl       control-rate samples: t, phase, commanded (sent) and measured joints
                           (deg, gripper 0-100), planned target, planned and measured
                           fingertip (table mm)
        events.jsonl       phase changes, contacts, safety stops, messages
        overhead/          overhead frames (3 Hz, the live server rate) + observations.jsonl (camera detections,
                           same frame), from the pizza_vision live server
        wrist/             wrist-camera frames (10 Hz) + frames.jsonl (timestamps)
        vlm/               MiniCPM-V calls: calls.jsonl (prompt, answer, latency) + the images
    robot/trials/index.jsonl   one line per trial: id, kind, outcome, reason, duration

Camera capture runs in its own process so it never slows the control loop.
"""

import hashlib
import json
import multiprocessing as mp
import time
import urllib.request
from pathlib import Path

TRIALS = Path(__file__).resolve().parent / "trials"
VISION = "http://127.0.0.1:8765"
WRIST = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB2.0_CAM1_USB2.0_CAM1-video-index0"


def _capture(trial_dir: str, stop, overhead_hz: float, wrist_hz: float):
    import cv2  # in the child only

    d = Path(trial_dir)
    obs_f = (d / "overhead" / "observations.jsonl").open("a")
    wr_f = (d / "wrist" / "frames.jsonl").open("a")
    cap = cv2.VideoCapture(WRIST, cv2.CAP_V4L2)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = None
    next_o = next_w = 0.0
    n = 0
    while not stop.is_set():
        now = time.time()
        if now >= next_o:
            next_o = now + 1.0 / overhead_hz
            try:
                with urllib.request.urlopen(VISION + "/raw_with_observation", timeout=2) as r:
                    body = r.read()
                k = int.from_bytes(body[:8], "big")
                obs = json.loads(body[8:8 + k])
                name = f"{obs['frame_id']:07d}.jpg"
                (d / "overhead" / name).write_bytes(body[8 + k:])
                obs_f.write(json.dumps({"t_fetch": round(now, 3), "file": name, "observation": obs}) + "\n")
                obs_f.flush()
            except OSError:
                pass
        if cap is not None and now >= next_w:
            next_w = now + 1.0 / wrist_hz
            cap.grab()                                   # drop the buffered frame
            ok, f = cap.read()
            if ok:
                n += 1
                name = f"{n:06d}.jpg"
                cv2.imwrite(str(d / "wrist" / name), f, [cv2.IMWRITE_JPEG_QUALITY, 90])
                wr_f.write(json.dumps({"t": round(time.time(), 3), "file": name}) + "\n")
                wr_f.flush()
        time.sleep(0.005)
    if cap is not None:
        cap.release()


class TrialRecorder:
    def __init__(self, kind: str, task: str, settings: dict | None = None, cameras: bool = True,
                 code: Path | None = None):
        self.t0 = time.time()
        self.id = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.t0))
        self.kind = kind
        self.dir = TRIALS / f"{self.id}_{kind}"
        (self.dir / "overhead").mkdir(parents=True, exist_ok=True)
        (self.dir / "wrist").mkdir(parents=True, exist_ok=True)
        self._joints = (self.dir / "joints.jsonl").open("w")
        self._events = (self.dir / "events.jsonl").open("w")
        self.phase = "start"
        self.phases: list[str] = []
        self.meta = {"id": self.id, "kind": kind, "task": task, "started": self.t0,
                     "settings": settings or {}, "outcome": None, "reason": None}
        if code is not None:
            self.meta["code_sha256"] = hashlib.sha256(code.read_bytes()).hexdigest()[:16]
        self._stop = mp.Event()
        self._proc = None
        if cameras:
            self._proc = mp.Process(target=_capture, args=(str(self.dir), self._stop, 3.0, 10.0),
                                    daemon=True)
            self._proc.start()

    def set_phase(self, phase: str, **info):
        self.phase = phase
        self.phases.append(phase)
        self.event("phase", phase=phase, **info)

    def event(self, kind: str, **info):
        self._events.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **info}) + "\n")
        self._events.flush()

    def joint(self, cmd, pos, grip_cmd, tip_cmd=None, tip_pos=None, target=None):
        """cmd: what the servos were sent (the action); target: the planned joints, when the
        controller adds a correction on top of them."""
        rec = {"t": round(time.time(), 4), "phase": self.phase,
               "cmd": [round(float(v), 3) for v in cmd] + [round(float(grip_cmd), 2)],
               "pos": [round(float(v), 3) for v in pos]}
        if target is not None:
            rec["target"] = [round(float(v), 3) for v in target]
        if tip_cmd is not None:
            rec["tip_cmd_table_mm"] = [round(float(v), 1) for v in tip_cmd]
            rec["tip_pos_table_mm"] = [round(float(v), 1) for v in tip_pos]
        self._joints.write(json.dumps(rec) + "\n")

    def finish(self, outcome: str, reason: str | None, **extra):
        if self._proc is not None:
            self._stop.set()
            self._proc.join(timeout=5)
        self._joints.close()
        self.meta.update({"outcome": outcome, "reason": reason, "phases": self.phases,
                          "ended": time.time(), "duration_s": round(time.time() - self.t0, 2), **extra})
        self.meta["frames"] = {"overhead": len(list((self.dir / "overhead").glob("*.jpg"))),
                               "wrist": len(list((self.dir / "wrist").glob("*.jpg")))}
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1, default=float))
        self.event("finish", outcome=outcome, reason=reason)
        self._events.close()
        with (TRIALS / "index.jsonl").open("a") as f:
            f.write(json.dumps({"id": self.id, "kind": self.kind, "outcome": outcome,
                                "reason": reason, "duration_s": self.meta["duration_s"],
                                "dir": self.dir.name}) + "\n")
        return self.dir
