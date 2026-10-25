"""Compare detections on saved frames with hand-marked references.

For every scenario (a glob of frames in references.json) the frames are fed in order to one
pipeline, as the live view would see them, and compared with the scene's references:

    pizza    detection rate; centre error in mm (reference circle fitted to the marked outline
             with the same camera model, so calibration error cancels and only the detector is
             measured) and in px; outline agreement (marked points -> detected outline, px)
    targets  same rigid offsets from the centre, so their error equals the centre error;
             directions are checked separately (top has larger y, right larger x, ...)
    trays    correct label at the right place / missing / wrong; pick point -> marked content
             centre distance (px and mm)
    marks    camera-drift check: cross positions vs. marked, px
    false    pieces reported on the (bare) pizza
"""

import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import overlay
from .calibration import Calibration
from .config import Config
from .geometry import fit_circle_robust
from .perception import Perception


def _stats(v) -> dict:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    return {
        "n": int(len(v)),
        "median": round(float(np.median(v)), 2),
        "p95": round(float(np.percentile(v, 95)), 2),
        "max": round(float(v.max()), 2),
        "mean": round(float(v.mean()), 2),
    }


def _reference_circle(cam, pts, z):
    P = cam.backproject(np.asarray(pts, float), z)[:, :2]
    c, r, res = fit_circle_robust(P)
    return c, r, float(np.sqrt(np.mean(res**2)))


def _outline_distance(cam, obs, pts, z) -> np.ndarray:
    c = np.array(obs["pizza"]["centre"]["table_mm"][:2])
    dense = cam.circle_px(c, obs["pizza"]["radius_mm"], z, 720)
    return np.array([np.min(np.linalg.norm(dense - p, axis=1)) for p in np.asarray(pts, float)])


def _check_directions(targets) -> bool:
    t = {x["name"]: x["table_mm"] for x in targets if x["valid"]}
    if len(t) < 5:
        return False
    c = t["centre"]
    return (
        t["top"][1] > c[1]
        and t["bottom"][1] < c[1]
        and t["right"][0] > c[0]
        and t["left"][0] < c[0]
    )


def evaluate_scenario(
    cfg: Config, cal: Calibration, scene: dict, name: str, files: list[str], out_dir: Path
) -> dict:
    p = Perception(cfg, cal)
    cam = cal.camera
    z_edge = cfg.scene.pizza_edge_height_mm
    ref_pts = scene["pizza_outline_px"]["points"]
    rc, rr, rrms = _reference_circle(cam, ref_pts, z_edge)
    ref_centre_px = cam.project(np.array([[rc[0], rc[1], cfg.scene.pizza_surface_height_mm]]))[0]
    rows = []
    for i, f in enumerate(files):
        img = cv2.imread(f)
        obs = p.observe(img)
        pz = obs["pizza"]
        row = {
            "frame": Path(f).name,
            "pizza_status": pz["status"],
            "latency_ms": obs["latency_ms"],
            "lighting": obs["lighting"]["status"],
            "arm_fraction": obs["arm"]["workspace_fraction"],
        }
        if pz["status"] in ("ok", "partially_occluded"):
            c = np.array(pz["centre"]["table_mm"][:2])
            row["centre_mm"] = c.tolist()
            row["centre_err_mm"] = float(np.linalg.norm(c - rc))
            row["centre_raw_err_mm"] = float(
                np.linalg.norm(np.array(pz["centre_raw_table_mm"]) - rc)
            )
            row["centre_err_px"] = float(
                np.linalg.norm(np.array(pz["centre"]["px"]) - ref_centre_px)
            )
            row["centre_sigma_mm"] = float(np.hypot(*pz["centre"]["sigma_mm"][:2]))
            row["centre_sigma_det_mm"] = float(pz["centre"]["sigma_detection_mm"])
            row["diameter_mm"] = pz["diameter_mm"]
            d = _outline_distance(cam, obs, ref_pts, z_edge)
            row["outline_mean_px"], row["outline_max_px"] = float(d.mean()), float(d.max())
            row["visible_fraction"] = pz["visible_fraction"]
        elif pz["status"] == "held":
            c = np.array(pz["centre"]["table_mm"][:2])
            row["held_centre_err_mm"] = float(np.linalg.norm(c - rc))
        row["target_directions_ok"] = _check_directions(obs["targets"])
        row["targets_occluded"] = [t["name"] for t in obs["targets"] if t.get("occluded_by_arm")]
        tr = {}
        for t in obs["trays"]:
            ref = scene["trays_px"].get(t["ingredient"])
            if t["status"] == "missing" or ref is None:
                tr[t["ingredient"]] = {
                    "result": "missing" if t["status"] == "missing" else "no_reference",
                    "status": t["status"],
                }
                continue
            pick = np.array(t["pick_point"]["px"])
            x0, y0, x1, y1 = ref["bbox"]
            inside = x0 - 8 <= pick[0] <= x1 + 8 and y0 - 8 <= pick[1] <= y1 + 8
            d_px = float(np.linalg.norm(pick - ref["content_centre"]))
            mm = cam.backproject(
                np.array([pick, ref["content_centre"]], float), cfg.scene.tray_content_height_mm
            )
            tr[t["ingredient"]] = {
                "result": "correct" if inside else "wrong_place",
                "status": t["status"],
                "pick_err_px": round(d_px, 1),
                "pick_err_mm": round(float(np.linalg.norm(mm[0, :2] - mm[1, :2])), 1),
            }
        row["trays"] = tr
        row["pieces_on_pizza"] = sum(1 for x in obs["pieces"] if x["location"] == "pizza")
        row["pieces_on_table"] = sum(1 for x in obs["pieces"] if x["location"] == "table")
        drift = obs["calibration"]["mark_drift_px"]
        row["mark_drift_px"] = drift
        rows.append(row)
        if i in (0, len(files) // 2, len(files) - 1):
            vis = overlay.draw(img, obs, p.last_debug.get("cam"), p.last_debug.get("arm_mask"))
            for q in ref_pts:
                cv2.drawMarker(
                    vis,
                    (int(round(q[0])), int(round(q[1]))),
                    (255, 255, 255),
                    cv2.MARKER_CROSS,
                    7,
                    1,
                )
            cv2.imwrite(
                str(out_dir / f"{name}__{Path(f).stem}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85]
            )
    n = len(rows)
    det = [r for r in rows if r["pizza_status"] in ("ok", "partially_occluded")]
    tray_res = {}
    for k in cfg.scene.ingredients:
        res = [r["trays"].get(k, {}).get("result") for r in rows]
        tray_res[k] = {
            "correct": res.count("correct"),
            "detected_this_frame": sum(
                1
                for r in rows
                if r["trays"].get(k, {}).get("result") == "correct"
                and r["trays"][k]["status"] in ("ok", "partially_occluded")
            ),
            "missing": res.count("missing"),
            "wrong_place": res.count("wrong_place"),
            "pick_err_mm": _stats(
                [
                    r["trays"][k].get("pick_err_mm")
                    for r in rows
                    if r["trays"].get(k, {}).get("result") == "correct"
                ]
            ),
        }
    cs = np.array([r["centre_mm"] for r in det]) if det else np.zeros((0, 2))
    return {
        "scenario": name,
        "frames": n,
        "pizza_detected": len(det),
        "pizza_held": sum(r["pizza_status"] == "held" for r in rows),
        "pizza_missing": sum(r["pizza_status"] == "missing" for r in rows),
        "centre_err_mm": _stats([r["centre_err_mm"] for r in det]),
        "centre_raw_err_mm": _stats([r["centre_raw_err_mm"] for r in det]),
        "centre_err_px": _stats([r["centre_err_px"] for r in det]),
        "repeatability_sd_mm": cs.std(axis=0).round(2).tolist() if len(cs) > 2 else None,
        "reported_sigma_mm": _stats([r["centre_sigma_mm"] for r in det]),
        "reported_detection_sigma_mm": _stats([r["centre_sigma_det_mm"] for r in det]),
        "outline_mean_px": _stats([r["outline_mean_px"] for r in det]),
        "diameter_mm": _stats([r["diameter_mm"] for r in det]),
        "target_directions_ok": sum(r["target_directions_ok"] for r in rows),
        "trays": tray_res,
        "false_pieces_on_pizza": sum(r["pieces_on_pizza"] for r in rows),
        "pieces_on_table": sum(r["pieces_on_table"] for r in rows),
        "lighting_status": sorted({r["lighting"] for r in rows}),
        "latency_ms": _stats([r["latency_ms"] for r in rows]),
        "reference": {
            "centre_mm": rc.round(2).tolist(),
            "diameter_mm": round(2 * rr, 1),
            "fit_rms_mm": round(rrms, 2),
        },
        "rows": rows,
    }


def evaluate_piece_manifest(cfg: Config, cal: Calibration, manifest_path: Path) -> dict:
    """Pieces pasted at known table positions (tools/make_piece_composites.py)."""
    man = json.loads(manifest_path.read_text())
    rows = []
    for name, m in man["frames"].items():
        obs = Perception(cfg, cal).observe(cv2.imread(str(manifest_path.parent / name)))
        exp = np.array(m["table_mm"][:2])
        cands = [p for p in obs["pieces"] if p["location"] == m["expected_location"]]
        best = (
            min(cands, key=lambda p: np.linalg.norm(np.array(p["centre"]["table_mm"][:2]) - exp))
            if cands
            else None
        )
        d = float(np.linalg.norm(np.array(best["centre"]["table_mm"][:2]) - exp)) if best else None
        hit = best is not None and best["ingredient"] == m["ingredient"] and d < 15
        rows.append(
            {
                "frame": name,
                "ingredient": m["ingredient"],
                "place": m["place"],
                "hit": hit,
                "found": best["ingredient"] if best else None,
                "err_mm": d,
                "nearest_target": best["nearest_target"] if best else None,
                "extra": [
                    (p["ingredient"], p["location"])
                    for p in obs["pieces"]
                    if p is not best and p["location"] in ("pizza", "table")
                ],
            }
        )
    hits = [r for r in rows if r["hit"]]
    return {
        "scenario": "semisynthetic_pieces",
        "frames": len(rows),
        "hits": len(hits),
        "position_err_mm": _stats([r["err_mm"] for r in hits]),
        "extra_detections": sum(len(r["extra"]) for r in rows),
        "rows": rows,
    }


def compare(cfg: Config, dir_a: str, dir_b: str) -> dict:
    """Mean detected displacement of the pizza and trays from frame set A to frame set B.

    For hands-on tests: shift the pizza by a ruler-measured amount between A and B and check
    that the detected displacement matches - no hand annotation needed.
    """
    cal = Calibration.load(cfg.calibration_file)

    def summary(d):
        p = Perception(cfg, cal)
        cs, trays = [], {}
        for f in sorted(glob.glob(str(Path(d) / "*.png"))):
            obs = p.observe(cv2.imread(f))
            if obs["pizza"]["status"] in ("ok", "partially_occluded"):
                cs.append(obs["pizza"]["centre"]["table_mm"][:2])
            for t in obs["trays"]:
                if t["status"] in ("ok", "partially_occluded"):
                    trays.setdefault(t["ingredient"], []).append(t["pick_point"]["table_mm"][:2])
        return np.array(cs), {k: np.array(v) for k, v in trays.items()}

    (ca, ta), (cb, tb) = summary(dir_a), summary(dir_b)
    out = {"pizza": None, "trays": {}}
    if len(ca) and len(cb):
        dv = cb.mean(axis=0) - ca.mean(axis=0)
        se = np.sqrt(ca.var(axis=0) / len(ca) + cb.var(axis=0) / len(cb))
        out["pizza"] = {
            "dx_mm": round(float(dv[0]), 1),
            "dy_mm": round(float(dv[1]), 1),
            "distance_mm": round(float(np.linalg.norm(dv)), 1),
            "frames": [len(ca), len(cb)],
            "std_err_mm": se.round(2).tolist(),
        }
    for k in sorted(set(ta) & set(tb)):
        dv = tb[k].mean(axis=0) - ta[k].mean(axis=0)
        out["trays"][k] = {
            "dx_mm": round(float(dv[0]), 1),
            "dy_mm": round(float(dv[1]), 1),
            "distance_mm": round(float(np.linalg.norm(dv)), 1),
        }
    return out


def main(cfg: Config, refs_path: Path, out_dir: Path):
    refs = json.loads(Path(refs_path).read_text())
    cal = Calibration.load(cfg.calibration_file)
    if cal is None:
        raise SystemExit("no calibration: run `pizza-vision calibrate` first")
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(refs_path).resolve().parent.parent
    report = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "calibration": cal.status,
        "references": str(refs_path),
        "scenarios": [],
    }
    for scene_name, scene in refs["scenes"].items():
        for name, pattern in scene["frame_globs"].items():
            files = sorted(glob.glob(str(root / pattern)))
            if not files:
                continue
            r = evaluate_scenario(cfg, cal, scene, name, files, out_dir)
            r["scene"] = scene_name
            report["scenarios"].append(r)
            s = r["centre_err_mm"]
            print(
                f"{name:26s} frames {r['frames']:3d}  pizza {r['pizza_detected']:3d} ok "
                f"{r['pizza_held']:2d} held {r['pizza_missing']:2d} missing  centre err mm "
                f"median {s.get('median', '-')} max {s.get('max', '-')}  trays correct "
                f"{sum(v['correct'] for v in r['trays'].values())}/{4 * r['frames']}"
            )
    man = root / "testdata" / "frames" / "semisynthetic_pieces" / "manifest.json"
    if man.exists():
        r = evaluate_piece_manifest(cfg, cal, man)
        report["pieces"] = r
        print(
            f"{'semisynthetic_pieces':26s} frames {r['frames']:3d}  pieces found {r['hits']}/"
            f"{r['frames']}  position err mm median {r['position_err_mm'].get('median', '-')} "
            f"max {r['position_err_mm'].get('max', '-')}  extra detections {r['extra_detections']}"
        )
    (out_dir / "evaluation.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out_dir / 'evaluation.json'}")
    return report
