"""Annotated live view: what the controller would receive, drawn on the camera frame."""

import cv2
import numpy as np

from .geometry import CameraModel

COL = {
    "pizza": (255, 0, 255),
    "target": (0, 255, 0),
    "target_bad": (0, 165, 255),
    "salami": (80, 60, 255),
    "mushrooms": (200, 200, 200),
    "cucumber": (60, 220, 60),
    "cheese": (0, 230, 255),
    "arm": (255, 255, 0),
    "axis_x": (0, 0, 255),
    "axis_y": (0, 255, 0),
    "text": (255, 255, 255),
    "warn": (0, 140, 255),
    "bad": (0, 0, 255),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX
TARGET_ABBR = {"centre": "C", "top": "T", "bottom": "B", "left": "L", "right": "R"}


def _txt(img, s, org, scale=0.5, col=(255, 255, 255), thick=1):
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, col, thick, cv2.LINE_AA)


def _pt(p):
    return int(round(p[0])), int(round(p[1]))


def draw(
    frame: np.ndarray,
    obs: dict,
    cam: CameraModel | None,
    arm_mask: np.ndarray | None = None,
    show_pieces: bool = True,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    if arm_mask is not None and arm_mask.any():
        tint = out.copy()
        tint[arm_mask > 0] = (0.5 * tint[arm_mask > 0] + 0.5 * np.array(COL["arm"])).astype(
            np.uint8
        )
        out = tint
        cnts, _ = cv2.findContours(arm_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, COL["arm"], 1)

    if cam is not None:  # table frame axes at cross R (100 mm arrows)
        o, x, y = cam.project(np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0.0]]))
        if np.isfinite([o, x, y]).all():
            cv2.arrowedLine(out, _pt(o), _pt(x), COL["axis_x"], 2, tipLength=0.15)
            cv2.arrowedLine(out, _pt(o), _pt(y), COL["axis_y"], 2, tipLength=0.15)
            _txt(out, "+x", _pt(x + [4, 4]), 0.45, COL["axis_x"])
            _txt(out, "+y (robot)", _pt(y + [6, 0]), 0.45, COL["axis_y"])

    for tr in obs.get("trays", []):
        if tr["status"] == "missing" or tr["polygon_px"] is None:
            continue
        col = COL.get(tr["ingredient"], (255, 255, 255))
        poly = np.round(np.array(tr["polygon_px"])).astype(np.int32)
        cv2.polylines(out, [poly], True, col, 2 if tr["status"] != "held" else 1, cv2.LINE_AA)
        top = poly[np.argmin(poly[:, 1])]
        label = f"{tr['ingredient']} {tr['confidence']:.2f}"
        if tr["status"] != "ok":
            label += f" [{tr['status']}]"
        _txt(out, label, (top[0] - 30, top[1] - 6), 0.5, col)
        cv2.drawMarker(out, _pt(tr["pick_point"]["px"]), col, cv2.MARKER_TILTED_CROSS, 14, 2)

    pz = obs.get("pizza") or {}
    if pz.get("status") not in (None, "missing") and pz.get("outline_px"):
        dashed = pz["status"] == "held"
        poly = np.round(np.array(pz["outline_px"])).astype(np.int32)
        if dashed:
            for i in range(0, len(poly), 2):
                cv2.line(out, tuple(poly[i]), tuple(poly[(i + 1) % len(poly)]), COL["pizza"], 2)
        else:
            cv2.polylines(out, [poly], True, COL["pizza"], 2, cv2.LINE_AA)
        for e in pz.get("edge_points_px") or []:
            cv2.circle(out, _pt(e), 1, (0, 255, 255), -1)
        c = pz["centre"]
        cv2.drawMarker(out, _pt(c["px"]), COL["pizza"], cv2.MARKER_CROSS, 22, 2)
        tm = c["table_mm"]
        _txt(
            out,
            f"pizza ({tm[0]:.0f}, {tm[1]:.0f}) mm +/-{max(c['sigma_mm']):.0f}  "
            f"D={pz['diameter_mm']:.0f}  [{pz['status']}]",
            (c["px"][0] - 150, c["px"][1] + 150),
            0.5,
            COL["pizza"],
        )
    elif pz.get("status") == "ok" and pz.get("ellipse_px"):  # uncalibrated mode
        c = pz["centre"]["px"]
        e = pz["ellipse_px"]
        cv2.ellipse(out, (_pt(c), (e["axes"][0], e["axes"][1]), e["angle_deg"]), COL["pizza"], 2)

    for tg in obs.get("targets", []):
        if not tg["valid"]:
            continue
        col = (
            COL["target"]
            if not tg["occluded_by_arm"] and tg["status"] in ("ok", "partially_occluded")
            else COL["target_bad"]
        )
        p = _pt(tg["px"])
        if cam is not None:
            ring = cam.circle_px(tg["table_mm"][:2], 12.0, tg["table_mm"][2], 24)
            cv2.polylines(out, [np.round(ring).astype(np.int32)], True, col, 2, cv2.LINE_AA)
        cv2.circle(out, p, 2, col, -1)
        lab = TARGET_ABBR[tg["name"]] + ("*" if tg.get("occupied_by") else "")
        _txt(out, lab, (p[0] + 10, p[1] - 8), 0.55, col, 2)

    if show_pieces:
        for pc in obs.get("pieces", []):
            col = COL.get(pc["ingredient"], (255, 255, 255))
            cv2.circle(out, _pt(pc["centre"]["px"]), 5, col, 1, cv2.LINE_AA)

    # status bar
    bar = np.zeros((44, w, 3), np.uint8)
    cal = obs.get("calibration", {})
    light = obs.get("lighting", {}).get("status", "?")
    found = sum(1 for t in obs.get("trays", []) if t["status"] in ("ok", "partially_occluded"))
    n_tr = len(obs.get("trays", []))
    err = cal.get("expected_error_mm") or 0
    s1 = (
        f"frame {obs.get('frame_id')}  {obs.get('latency_ms', 0):.0f} ms"
        f" | calib: {cal.get('status')} (+/-{err:.0f} mm) | light: {light}"
        f" | pizza: {pz.get('status')} | trays {found}/{n_tr}"
        f" | pieces {len(obs.get('pieces', []))}"
    )
    _txt(bar, s1, (8, 17), 0.48)
    warn = "; ".join(obs.get("warnings", [])) or "no warnings"
    miss = ", ".join(obs.get("missing", []))
    _txt(
        bar,
        f"ROBOT MOTION: DISABLED | missing: {miss or 'none'} | {warn}",
        (8, 37),
        0.45,
        COL["warn"] if obs.get("warnings") or miss else COL["text"],
    )
    return np.vstack([out, bar])
