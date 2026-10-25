"""pizza-vision command line. Nothing here talks to the robot's serial bus."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import calibration as calib
from . import camera as C
from . import config as cfgmod
from . import overlay
from .perception import Perception

ROOT = cfgmod.ROOT


def _grab(src, n: int = 1, settle: int = 10) -> np.ndarray:
    """Average of n fresh frames (after letting auto exposure settle)."""
    if isinstance(src, C.Camera):
        last = -1
        for _ in range(settle):
            while src.latest()[2] == last:
                time.sleep(0.01)
            last = src.latest()[2]
    frames = []
    last = -1
    while len(frames) < n:
        f, _, k = src.latest()
        if k != last:
            frames.append(f.astype(np.float32))
            last = k
        else:
            time.sleep(0.01)
    return np.mean(frames, axis=0).round().astype(np.uint8)


def _make_reasoner(cfg):
    from .reasoner import Reasoner, ReasonerError

    try:
        return Reasoner(cfg.reasoner, cfg.scene.ingredients)
    except ReasonerError as e:
        print(f"scene reasoner off: {e}")
        return None


def cmd_live(a, cfg):
    from .server import LiveService, serve

    cal = calib.Calibration.load(cfg.calibration_file)
    if cal is None:
        print("no calibration yet: showing pixel-only detections (run `calibrate`)")
    src = C.open_source(a.source, cfg.camera)
    svc = LiveService(
        src,
        Perception(cfg, cal),
        Path(a.snapshot_dir),
        Path(a.jsonl) if a.jsonl else None,
        a.window,
        a.max_fps,
        None if a.no_reasoner else _make_reasoner(cfg),
    )
    try:
        serve(svc, a.host, a.port)
    finally:
        src.close()


def cmd_snapshot(a, cfg):
    cal = calib.Calibration.load(cfg.calibration_file)
    src = C.open_source(a.source, cfg.camera)
    try:
        frame = _grab(src)
    finally:
        src.close()
    p = Perception(cfg, cal)
    obs = p.observe(frame)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d-%H%M%S")
    cv2.imwrite(str(out / f"{stem}-raw.png"), frame)
    vis = overlay.draw(frame, obs, p.last_debug.get("cam"), p.last_debug.get("arm_mask"))
    cv2.imwrite(str(out / f"{stem}-overlay.jpg"), vis)
    (out / f"{stem}-observation.json").write_text(json.dumps(obs, indent=1))
    if a.json:
        print(json.dumps(obs, indent=1))
        return
    pz = obs["pizza"]
    print(f"pizza: {pz['status']}", end="")
    if pz.get("centre"):
        c = pz["centre"]
        print(
            f"  px {c['px']}  table_mm {c.get('table_mm')} +/- {c.get('sigma_mm')}  "
            f"diameter {pz.get('diameter_mm')} mm"
        )
    else:
        print(f"  ({pz.get('reason')})")
    for t in obs.get("targets", []):
        print(
            f"  target {t['name']:6s} px {t['px']}  table_mm {t['table_mm']}  +/- {t['sigma_mm']}"
        )
    for t in obs.get("trays", []):
        pp = t["pick_point"]
        print(
            f"tray {t['ingredient']:9s} {t['status']:18s} conf {t['confidence']:.2f}  "
            f"pick table_mm {pp['table_mm'] if pp else None}"
        )
    print(
        f"pieces: {len(obs.get('pieces', []))}  missing: {obs['missing'] or 'none'}  "
        f"warnings: {obs['warnings'] or 'none'}  latency {obs['latency_ms']} ms"
    )
    print(f"saved {out}/{stem}-*")


def _live_reason(url: str, question: str | None, timeout: float) -> dict | None:
    """Ask a running `pizza-vision live` (it holds the camera); None if it is not running."""
    import urllib.error
    import urllib.parse
    import urllib.request

    try:
        urllib.request.urlopen(url + "/health", timeout=1).close()
    except (urllib.error.URLError, OSError):
        return None
    q = urllib.parse.urlencode({"q": question or ""})
    req = urllib.request.Request(f"{url}/reason?{q}", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout + 5) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read() or b"{}") or {"error": f"HTTP {e.code}"}


def print_reasoning(res: dict):
    if "schema" not in res:
        print(f"reasoner failed: {res.get('error')}")
        return
    c, pl, n = res["check"], res["plan"] or {}, res["next_action"]
    calls = "  ".join(f"{k} {v['ms']} ms" for k, v in res["calls"].items())
    print(f"{res['model']}  frame {res['frame_id']}  {res['latency_ms']} ms ({calls})")
    for k, v in (res["errors"] or {}).items():
        print(f"{k} failed: {v}")
    if "trays" in c:
        bad = [
            f"{t['ingredient']} tray holds {t['model_says']}" for t in c["trays"] if not t["agree"]
        ]
        print("tray labels: " + ("; ".join(bad) if bad else f"all {len(c['trays'])} confirmed"))
    if "over_workspace" in c:
        print(
            f"over workspace: {c['over_workspace']}  person at table: {c['person_at_table']}"
            + (f"  ({c['what']})" if c["what"] else "")
        )
        if c["detector_missed"]:
            print(f"trays the detector missed: {c['detector_missed']}")
    if pl.get("scene_summary"):
        print(f"scene: {pl['scene_summary']}")
    act = f"{n['ingredient']} -> {n['target']}" if n.get("ingredient") else "none"
    print(f"next action: {act}  [{'valid' if n['valid'] else 'not valid: ' + n['reason']}]")
    for k in ("pick_point", "place_point"):
        if n.get(k):
            print(f"  {k} table_mm {n[k]['table_mm']}  +/- {n[k]['sigma_mm']}")
    if pl.get("reason"):
        print(f"  because: {pl['reason']}")
    if pl.get("answer"):
        print(f"answer: {pl['answer']}")


def cmd_reason(a, cfg):
    from .reasoner import ReasonerError

    res = None
    if not (a.image or a.source):
        res = _live_reason(a.live.rstrip("/"), a.ask, cfg.reasoner.timeout_s)
        if res is not None:
            print(f"(asked the running live view at {a.live})")
    if res is None:
        reasoner = _make_reasoner(cfg)
        if reasoner is None:
            sys.exit(1)
        if a.image:
            frame = cv2.imread(a.image)
            if frame is None:
                sys.exit(f"cannot read {a.image}")
        else:
            src = C.open_source(a.source, cfg.camera)
            try:
                frame = _grab(src)
            finally:
                src.close()
        p = Perception(cfg, calib.Calibration.load(cfg.calibration_file))
        obs = p.observe(frame)
        vis = overlay.draw(frame, obs, p.last_debug.get("cam"), p.last_debug.get("arm_mask"))
        try:
            res = reasoner.reason(obs, frame, vis, a.ask)
        except ReasonerError as e:
            sys.exit(f"reasoner failed: {e}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{time.strftime('%Y%m%d-%H%M%S')}-reasoning.json"
    path.write_text(json.dumps(res, indent=1))
    if a.json:
        print(json.dumps(res, indent=1))
    else:
        print_reasoning(res)
    print(f"saved {path}")


def cmd_calibrate(a, cfg):
    if a.image:
        frame = cv2.imread(a.image)
        if frame is None:
            sys.exit(f"cannot read {a.image}")
    else:
        src = C.open_source(a.source, cfg.camera)
        try:
            frame = _grab(src, n=a.frames)
        finally:
            src.close()
    prev = calib.Calibration.load(cfg.calibration_file)
    arc = calib.pizza_arc_for_calibration(frame)
    inp = calib.gather(frame, cfg, arc)
    method = "measured" if cfg.distances_mm else "bootstrap"
    print(
        f"marks found: {sorted(inp.marks_px)}  lines: {sorted(inp.lines)}  "
        f"pizza outline points: {0 if arc is None else len(arc)}  distances: {len(inp.distances)}"
    )
    cal = calib.solve(inp, prev.camera if (prev and method == "measured") else None, method)
    cal.expected_error_mm = calib.expected_errors(cal, cfg)
    out = cfg.calibration_file
    cal.save(out)
    cv2.imwrite(str(out.with_suffix(".png")), frame)
    cv2.imwrite(str(out.with_name(out.stem + "_overlay.jpg")), draw_calibration(frame, cal, cfg))
    d = cal.to_dict()
    print(
        json.dumps(
            {
                k: d[k]
                for k in (
                    "status",
                    "residuals",
                    "predictions",
                    "expected_error_mm",
                    "marks",
                    "notes",
                )
            },
            indent=1,
        )
    )
    print(f"saved {out} (+ {out.with_suffix('.png').name}, {out.stem}_overlay.jpg)")
    if cal.status != "measured":
        r_f = cal.predictions.get(f"distance_{cfg.origin_mark}_{cfg.axis_mark}_mm")
        print(
            f"\nProvisional. Measure the {cfg.origin_mark}-{cfg.axis_mark} cross distance "
            f"(predicted {r_f[0]} +/- {r_f[1]} mm) and see README 'Calibration' for the rest."
        )


def draw_calibration(frame, cal, cfg) -> np.ndarray:
    cam = cal.camera
    out = frame.copy()
    for x in range(-400, 401, 50):
        a = cam.project(np.c_[np.full(80, x), np.linspace(-500, 100, 80), np.zeros(80)])
        a = a[np.isfinite(a).all(axis=1)]
        cv2.polylines(
            out, [a.astype(np.int32)], False, (0, 200, 255) if x % 100 == 0 else (0, 100, 130), 1
        )
    for y in range(-500, 101, 50):
        a = cam.project(np.c_[np.linspace(-400, 400, 80), np.full(80, y), np.zeros(80)])
        a = a[np.isfinite(a).all(axis=1)]
        cv2.polylines(
            out, [a.astype(np.int32)], False, (0, 200, 255) if y % 100 == 0 else (0, 100, 130), 1
        )
    for x in range(-300, 301, 100):
        for y in range(-400, 1, 100):
            p = cam.project(np.array([[x, y, 0.0]]))[0]
            if np.isfinite(p).all():
                cv2.putText(
                    out,
                    f"{x},{y}",
                    (int(p[0]) + 2, int(p[1]) - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.32,
                    (0, 255, 255),
                    1,
                )
    for name, m in cal.marks.items():
        if "px" in m:
            p = (int(round(m["px"][0])), int(round(m["px"][1])))
            cv2.drawMarker(out, p, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(
                out, name, (p[0] + 8, p[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
            )
    cv2.putText(
        out,
        f"calibration: {cal.status} ({cal.method}), workspace 1-sigma "
        f"{cal.expected_error_mm.get('workspace_rms')} mm",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    return out


def cmd_capture(a, cfg):
    src = C.open_source(a.source, cfg.camera)
    d = Path(a.out) / a.label
    d.mkdir(parents=True, exist_ok=True)
    try:
        _grab(src, n=1)
        for i in range(a.n):
            f = _grab(src, n=1, settle=0)
            p = d / f"{time.strftime('%Y%m%d-%H%M%S')}-{i:03d}.png"
            cv2.imwrite(str(p), f)
            print(p)
            time.sleep(a.interval)
    finally:
        src.close()


def cmd_camera(a, cfg):
    dev = a.device or cfg.camera.device
    if a.action == "info":
        for name, c in C.list_controls(dev).items():
            flag = "" if c["value"] == c["default"] else "   <- not default"
            print(
                f"{name:34s} value {c['value']:>6}  default {c['default']:>6}  "
                f"range [{c['min']}, {c['max']}]{flag}"
            )
    elif a.action == "restore":
        print(C.restore_defaults(dev) or "all controls already at their defaults")
    elif a.action == "set":
        print(C.set_control(dev, a.name, int(a.value)))
    elif a.action == "save":
        Path(a.file).write_text(json.dumps(C.snapshot_controls(dev), indent=1))
        print(f"saved {a.file}")
    elif a.action == "load":
        print(C.apply_controls(dev, json.loads(Path(a.file).read_text())))


def cmd_evaluate(a, cfg):
    from . import evaluate

    evaluate.main(cfg, Path(a.refs), Path(a.out))


def cmd_compare(a, cfg):
    from . import evaluate

    print(json.dumps(evaluate.compare(cfg, a.before, a.after), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pizza-vision", description=__doc__)
    ap.add_argument("--config", default=str(cfgmod.DEFAULT_CONFIG))
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("live", help="live annotated view + /observation.json")
    s.add_argument("--source", help="camera device, image/dir/video (default: config camera)")
    s.add_argument("--host", default="127.0.0.1", help="0.0.0.0 shares it on the network")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--window", action="store_true", help="also show an OpenCV window")
    s.add_argument("--jsonl", help="append every observation to this file")
    s.add_argument("--snapshot-dir", default=str(ROOT / "testdata" / "frames"))
    s.add_argument("--max-fps", type=float, default=15.0)
    s.add_argument("--no-reasoner", action="store_true", help="disable POST /reason")
    s.set_defaults(fn=cmd_live)

    s = sub.add_parser("reason", help="ask the scene reasoner (VLM) about the current frame")
    s.add_argument("--ask", help='operator instruction or question, e.g. "salami on every side"')
    s.add_argument("--image", help="a saved frame instead of the camera")
    s.add_argument("--source", help="camera device or file (skips the running live view)")
    s.add_argument("--live", default="http://127.0.0.1:8765", help="live view to ask first")
    s.add_argument("--out", default=str(ROOT / "out"))
    s.add_argument("--json", action="store_true", help="print the full result")
    s.set_defaults(fn=cmd_reason)

    s = sub.add_parser("snapshot", help="one frame -> observation JSON + annotated image")
    s.add_argument("--source")
    s.add_argument("--out", default=str(ROOT / "out"))
    s.add_argument("--json", action="store_true", help="print the full observation")
    s.set_defaults(fn=cmd_snapshot)

    s = sub.add_parser("calibrate", help="camera <-> table calibration (provisional or measured)")
    s.add_argument("--source")
    s.add_argument("--image", help="calibrate from a saved frame instead of the camera")
    s.add_argument("--frames", type=int, default=8, help="frames averaged against sensor noise")
    s.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser("capture", help="save raw test frames under testdata/frames/<label>/")
    s.add_argument("label")
    s.add_argument("--n", type=int, default=5)
    s.add_argument("--interval", type=float, default=0.5)
    s.add_argument("--source")
    s.add_argument("--out", default=str(ROOT / "testdata" / "frames"))
    s.set_defaults(fn=cmd_capture)

    s = sub.add_parser("camera", help="V4L2 controls of the overhead camera")
    s.add_argument(
        "action",
        choices=["info", "restore", "set", "save", "load"],
        help="restore = driver defaults; save/load = exact snapshot in --file",
    )
    s.add_argument("name", nargs="?")
    s.add_argument("value", nargs="?")
    s.add_argument("--device")
    s.add_argument("--file", default=str(ROOT / "config" / "camera_controls.json"))
    s.set_defaults(fn=cmd_camera)

    s = sub.add_parser("evaluate", help="compare detections with manual references")
    s.add_argument("--refs", default=str(ROOT / "testdata" / "references.json"))
    s.add_argument("--out", default=str(ROOT / "testdata" / "results"))
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("compare", help="detected pizza/tray displacement between two frame folders")
    s.add_argument(
        "before", help="folder of frames before the move, e.g. testdata/frames/shift_ref"
    )
    s.add_argument("after", help="folder of frames after the move")
    s.set_defaults(fn=cmd_compare)

    a = ap.parse_args(argv)
    cfg = cfgmod.load(a.config)
    a.fn(a, cfg)


if __name__ == "__main__":
    main()
