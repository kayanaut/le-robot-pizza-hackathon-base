"""Read-only joint logger for hand-guided touches: torque stays off, nothing is written to the servos.

    python robot/joint_logger.py OUT.jsonl [--seconds 120] [--hz 10]

Run it with the LeRobot venv's python (le-robot-default/lerobot/.venv). Stops after --seconds
or when a file named STOP appears next to OUT.
"""

import argparse
import json
import time
from pathlib import Path

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A7A057301-if00"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--hz", type=float, default=10.0)
    a = ap.parse_args()
    out = Path(a.out)
    stop = out.with_name("STOP")
    bus = SO101Follower(SO101FollowerConfig(port=PORT, id="pizza_follower")).bus
    bus.connect()  # pings the motors; no writes
    try:
        torque = bus.sync_read("Torque_Enable", normalize=False, num_retry=3)
        if any(torque.values()):
            raise SystemExit(f"torque is on for {[m for m, v in torque.items() if v]}: not logging")
        t0 = time.time()
        with out.open("w") as f:
            while time.time() - t0 < a.seconds and not stop.exists():
                t = time.time()
                q = bus.sync_read("Present_Position", num_retry=3)
                f.write(json.dumps({"t": round(t, 3), **{k: round(v, 2) for k, v in q.items()}}) + "\n")
                f.flush()
                time.sleep(max(0.0, 1.0 / a.hz - (time.time() - t)))
    finally:
        bus.disconnect(disable_torque=False)  # torque was never enabled


if __name__ == "__main__":
    main()
