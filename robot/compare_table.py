"""Speed / precision / success table, with vs. without MiniCPM -> robot/trials/COMPARISON_TABLE.md

    PY=~/Desktop/pizza_hackathon/projects/le-robot-default/lerobot/.venv/bin/python
    $PY robot/compare_table.py

Uses the valid A/B episodes (note "A/B MiniCPM: with|without", no ab_invalid mark). Per run:
* speed: run time, time to the first release over the pizza, time spent waiting on MiniCPM;
* precision: grasp depth error (real fingertip vs. planned depth), grasp xy error (real vs.
  planned fingertip at that moment), placement error (target to the centre of the new topping
  in the overhead before/after patch, trays masked; not where the pizza was moved by hand);
* success: outcome, attempts; side effects: tray pushed, lift-check and safety stops.
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pick_demo import PROFILES  # noqa: E402
from vlm_checks import change_mask, mm_per_px_at, tray_mask, white_mask  # noqa: E402

TRIALS = HERE / "trials"
DELIVERED = ("success", "partial_success")


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def placement_error_mm(d: Path, m: dict) -> float | None:
    """Target to the centre of the new topping (trays masked), mm; None if nothing found."""
    if not (d / "target_before.jpg").exists() or m["outcome"] not in DELIVERED:
        return None
    if "pizza was moved" in (m.get("review") or "") or "pizza moved" in (m.get("review") or ""):
        return None
    obs = load(d / "overhead" / "observations.jsonl")
    tgt = next(t for t in m["observation_at_start"]["targets"] if t["name"] == m["targets_table_mm"]["drop_name"])
    P = PROFILES[m.get("ingredient") or m["kind"].removesuffix("_pick")]
    hx, hy = P["patch_half_px"]
    b, a = cv2.imread(str(d / "target_before.jpg")), cv2.imread(str(d / "target_after.jpg"))
    ex = tray_mask([obs[0]["observation"], obs[-1]["observation"]], (720, 1280), tgt["px"], (hx, hy))
    ex = ex[:b.shape[0], :b.shape[1]]
    mask = (white_mask if P["label"] == "white" else change_mask)(b, a, ex)
    if mask.sum() < 20:
        return None
    ys, xs = np.nonzero(mask)
    u, v = tgt["px"]
    cx, cy = u - max(0, int(u) - hx), v - max(0, int(v) - hy)      # target inside the (clipped) patch
    mmpp = mm_per_px_at(tgt["px"])
    return float(np.hypot((xs.mean() - cx) * mmpp[0], (ys.mean() - cy) * mmpp[1]))


def episode(d: Path, m: dict) -> dict:
    ev = load(d / "events.jsonl")
    calls = load(d / "vlm" / "calls.jsonl")
    tr = m.get("transfers") or []
    t_rel = next((e["t"] for e in ev if "release check" in e.get("text", "")), None)
    t_depth = next((e["t"] for e in ev if "at grasp depth" in e.get("text", "")), None)
    xy_err = None
    if t_depth is not None:
        J = load(d / "joints.jsonl")
        r = min(J, key=lambda x: abs(x["t"] - t_depth))
        if "tip_cmd_table_mm" in r:
            xy_err = float(np.hypot(*np.subtract(r["tip_pos_table_mm"][:2], r["tip_cmd_table_mm"][:2])))
    vlm_s = sum(c.get("ms") or 0 for c in calls) / 1000
    vlm_s += sum((c.get("reasoning") or {}).get("latency_ms") or 0 for c in calls) / 1000
    texts = " ".join(e.get("text", "") for e in ev)
    return {"outcome": m["outcome"], "moved": m["outcome"] != "precheck_stop", "duration": m.get("duration_s"),
            "t_release": None if t_rel is None else t_rel - m["started"], "vlm_s": vlm_s, "attempts": len(tr),
            "depth_err": [abs(t["z_tip_real_mm"] - t["z_grasp_mm"]) for t in tr if t.get("z_tip_real_mm") is not None],
            "xy_err": xy_err, "place_err": placement_error_mm(d, m), "table_z": m.get("z_contact_mm"),
            "tray_moved": m.get("tray_moved_mm"), "lift_trip": "lifted the" in (m.get("reason") or ""),
            "safety_stop": "SAFETY STOP" in texts and m["outcome"] != "precheck_stop"}


def mean(xs, nd=1):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return f"{st.mean(xs):.{nd}f}" if xs else "-"


def med(xs, nd=0):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return f"{st.median(xs):.{nd}f} (n={len(xs)})" if xs else "-"


def rows_for(g: list[dict]) -> dict:
    moved = [r for r in g if r["moved"]]
    n_del = sum(r["outcome"] in DELIVERED for r in moved)
    return {
        "Runs (valid)": str(len(g)),
        "Stopped before motion (gate)": str(sum(not r["moved"] for r in g)),
        "Success / partial / failure": f"{sum(r['outcome'] == 'success' for r in g)} / "
                                       f"{sum(r['outcome'] == 'partial_success' for r in g)} / "
                                       f"{sum(r['outcome'] == 'failure' for r in g)}",
        "Delivered, of runs that moved": f"{n_del}/{len(moved)}" + (f" ({100 * n_del / len(moved):.0f}%)" if moved else ""),
        "Delivered, of all runs": f"{n_del}/{len(g)}" + (f" ({100 * n_del / len(g):.0f}%)" if g else ""),
        "Run time, s (runs that moved)": mean([r["duration"] for r in moved], 0),
        "Time to first release, s": mean([r["t_release"] for r in moved], 0),
        "Waiting on MiniCPM, s/run": mean([r["vlm_s"] for r in g], 1),
        "Grasp attempts/run": mean([r["attempts"] for r in moved], 1),
        "Grasp depth error, mm": mean([x for r in moved for x in r["depth_err"]], 1),
        "Grasp xy error, mm": mean([r["xy_err"] for r in moved], 1),
        "Placement error, mm (median)": med([r["place_err"] for r in moved]),
        "Table found by probe, mm": mean([r["table_z"] for r in moved], 1),
        "Tray pushed > 15 mm": str(sum((r["tray_moved"] or 0) > 15 for r in moved)),
        "Lift-check stops": str(sum(r["lift_trip"] for r in moved)),
    }


def main():
    eps = []
    for d in sorted(p for p in TRIALS.iterdir() if (p / "meta.json").exists()):
        m = json.loads((d / "meta.json").read_text())
        note = m.get("note") or ""
        if note.startswith("A/B MiniCPM:") and not m.get("ab_invalid"):
            r = episode(d, m)
            r.update(arm=note.split(":", 1)[1].split()[0], ingredient=m.get("ingredient"), id=d.name.split("_")[0])
            eps.append(r)
    arms = ("with", "without")
    overall = {a: rows_for([r for r in eps if r["arm"] == a]) for a in arms}
    out = ["# With vs. without MiniCPM-V: speed, precision, success", "",
           "Generated by `robot/compare_table.py` from the valid A/B episodes (25 Oct, same code, trays and",
           "targets; runs alternate with / without per ingredient). The excluded runs and the episode-by-episode",
           "reading are in [MINICPM_COMPARISON.md](MINICPM_COMPARISON.md). Few runs per cell: read the",
           "differences as indications, not statistics.", "",
           "| Metric | With MiniCPM | Without MiniCPM |", "|---|---|---|"]
    for k in overall["with"]:
        out.append(f"| {k} | {overall['with'][k]} | {overall['without'][k]} |")
    out += ["", "**Reading:**", "",
            "* **Speed:** MiniCPM adds about 2 s per run (gate 1-3 s, about 0.5 s per release question).",
            "  The run-time gap also mixes in which ingredients each arm got (salami and mushrooms take longer).",
            "* **Precision:** the motion is the same controller either way. Grasp depth and xy errors are 1-3 mm",
            "  in both arms, and placement is within about 15-30 mm of the target where it could be measured",
            "  (few runs).",
            "* **Success:** MiniCPM's own effect is the 2 false gate stops (trays read 'empty'/'other'). The",
            "  'with' failures that moved the arm are mechanical: trays pushed into the target patch, and one",
            "  lift-check stop. They are not MiniCPM decisions; its 'held' answer never changed a retry.",
            "  With 1-2 runs per cell, the per-ingredient differences are not significant."]
    out += ["", "## Per ingredient", "",
            "| Ingredient | Arm | Runs | Gate stops | Delivered (of moved) | Run time s | Time to release s | "
            "Depth err mm | xy err mm | Placement err mm | Tray pushed |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in eps:
        by[(r["ingredient"], r["arm"])].append(r)
    for (ing, arm) in sorted(by):
        x = rows_for(by[(ing, arm)])
        out.append(f"| {ing} | {arm} | {x['Runs (valid)']} | {x['Stopped before motion (gate)']} | "
                   f"{x['Delivered, of runs that moved']} | {x['Run time, s (runs that moved)']} | "
                   f"{x['Time to first release, s']} | {x['Grasp depth error, mm']} | {x['Grasp xy error, mm']} | "
                   f"{x['Placement error, mm (median)']} | {x['Tray pushed > 15 mm']} |")
    out += ["", "## Per run", "", "| Run | Ingredient | Arm | Outcome | s | Depth err mm | xy err mm | Placement err mm |",
            "|---|---|---|---|---|---|---|---|"]
    for r in eps:
        out.append(f"| {r['id']} | {r['ingredient']} | {r['arm']} | {r['outcome']} | {mean([r['duration']], 0)} | "
                   f"{mean(r['depth_err'])} | {mean([r['xy_err']])} | {mean([r['place_err']], 0)} |")
    (TRIALS / "COMPARISON_TABLE.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
