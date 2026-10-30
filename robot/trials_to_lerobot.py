"""Convert recorded trials (robot/trials/) into a LeRobot dataset for training.

    PY=~/Desktop/pizza_hackathon/projects/le-robot-default/lerobot/.venv/bin/python
    $PY robot/trials_to_lerobot.py                          # every *_pick trial where the arm moved
    $PY robot/trials_to_lerobot.py --kinds salami_pick --outcomes success --out robot/datasets/salami_good

One trial = one episode, resampled to a uniform 30 Hz (LeRobot derives timestamps from the
frame index). Per frame:
    observation.state         measured joints, deg (5 arm joints) + gripper 0-100
    action                    joints sent to the servos (same order)
    observation.images.top    overhead camera (latest frame at that time, 640x360)
    observation.images.wrist  wrist camera (latest frame, 640x480)
    task                      the trial's task string
Failures are kept on purpose: meta/trial_outcomes.jsonl maps each episode index to its trial
id, outcome (success / partial_success / failure / aborted ...) and reason, so a training run
can filter or weight episodes.
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TRIALS = HERE / "trials"
NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos",
         "gripper.pos"]
FPS = 30
TOP = (640, 360)


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def frames_at(times: np.ndarray, stamps: np.ndarray) -> np.ndarray:
    """Index of the latest frame at or before each time (the first frame before it starts)."""
    return np.clip(np.searchsorted(stamps, times, side="right") - 1, 0, len(stamps) - 1)


def trial_frames(d: Path):
    J = load_jsonl(d / "joints.jsonl")
    O = load_jsonl(d / "overhead" / "observations.jsonl")
    W = load_jsonl(d / "wrist" / "frames.jsonl")
    if len(J) < 10 or not O or not W:
        return None
    t = np.array([r["t"] for r in J])
    pos = np.array([r["pos"] for r in J], float)
    cmd = np.array([[v if v is not None else p for v, p in zip(r["cmd"], r["pos"])] for r in J], float)
    grid = np.arange(t[0], t[-1], 1.0 / FPS)
    state = np.stack([np.interp(grid, t, pos[:, k]) for k in range(6)], 1).astype(np.float32)
    action = np.stack([np.interp(grid, t, cmd[:, k]) for k in range(6)], 1).astype(np.float32)
    o_t = np.array([o["observation"]["timestamp"] for o in O])
    order = np.argsort(o_t)
    O, o_t = [O[i] for i in order], o_t[order]
    w_t = np.array([w["t"] for w in W])
    oi, wi = frames_at(grid, o_t), frames_at(grid, w_t)
    return grid, state, action, [d / "overhead" / O[i]["file"] for i in oi], [d / "wrist" / W[i]["file"] for i in wi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "datasets" / "pizza_pick"))
    ap.add_argument("--repo-id", default="local/pizza_pick")
    ap.add_argument("--kinds", nargs="+", default=None, help="e.g. cheese_pick salami_pick (default: all *_pick)")
    ap.add_argument("--outcomes", nargs="+", default=None, help="keep only these outcomes (default: all where the arm moved)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = Path(a.out)
    if out.exists():
        if not a.overwrite:
            raise SystemExit(f"{out} exists (use --overwrite)")
        shutil.rmtree(out)
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": NAMES},
        "action": {"dtype": "float32", "shape": (6,), "names": NAMES},
        "observation.images.top": {"dtype": "video", "shape": (TOP[1], TOP[0], 3),
                                   "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (480, 640, 3),
                                     "names": ["height", "width", "channels"]},
    }
    ds = LeRobotDataset.create(a.repo_id, FPS, features, root=out, robot_type="so101_follower", use_videos=True)
    sidecar = []
    for d in sorted(p for p in TRIALS.iterdir() if p.is_dir()):
        meta_p = d / "meta.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        kind_ok = meta["kind"] in a.kinds if a.kinds else meta["kind"].endswith("_pick")
        if not kind_ok or (a.outcomes and meta["outcome"] not in a.outcomes):
            continue
        tf = trial_frames(d)
        if tf is None:
            print(f"skip {d.name}: arm never moved or no camera frames ({meta['outcome']})")
            continue
        grid, state, action, tops, wrists = tf
        cache = {}

        def img(path: Path, size=None):
            if path not in cache:
                cache.clear()                     # consecutive frames repeat: keep one decoded
                im = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                cache[path] = cv2.resize(im, size, interpolation=cv2.INTER_AREA) if size else im
            return cache[path]

        for k in range(len(grid)):
            ds.add_frame({"observation.state": state[k], "action": action[k],
                          "observation.images.top": img(tops[k], TOP).copy(),
                          "observation.images.wrist": img(wrists[k]).copy(),
                          "task": meta["task"]})
        ds.save_episode(parallel_encoding=False)      # one camera at a time: AV1 encoding of both
                                                   # in parallel used >6 GB and hit the OOM killer
        sidecar.append({"episode_index": len(sidecar), "trial": d.name, "outcome": meta["outcome"],
                        "reason": meta.get("reason"), "phases": meta.get("phases"), "frames": len(grid),
                        "delivered_mm2": meta.get("delivered_mm2"),
                        "transfers": meta.get("transfers") or meta.get("grasps"),   # grasps: older runs
                        "vlm_drop": meta.get("vlm_drop"), "relabelled": meta.get("relabelled"),
                        "ingredient": meta.get("ingredient", meta["kind"].removesuffix("_pick")),
                        "detector_gain": meta.get("detector_gain", meta.get("cheese_on_pizza_gain_mm2"))})
        print(f"episode {len(sidecar) - 1}: {d.name}  {meta['outcome']}  {len(grid)} frames")
    ds.finalize()
    (out / "meta").mkdir(exist_ok=True)
    (out / "meta" / "trial_outcomes.jsonl").write_text("".join(json.dumps(s, default=float) + "\n" for s in sidecar))
    print(f"{len(sidecar)} episodes -> {out}")


if __name__ == "__main__":
    main()
