"""Frame -> structured observation for a robot controller.

Every expected object (the pizza, the five placement targets, one tray per ingredient) is
always present in the output with an explicit status, so a controller never has to infer
"missing" from an absent key:

    ok                  seen in this frame
    partially_occluded  seen in this frame, part of it hidden (usually by the arm)
    held                not reliably seen now; last good estimate, see age_s
    missing             not available; `reason` says why, positions are null

Positions always carry the image pixel (`px`) and, separately, the table-frame position
(`table_mm`) with its 1-sigma uncertainty. `robot_mm` stays null until the robot base is
registered to the table frame (see README). Nothing here commands the robot.
"""

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import calibration as calib
from . import features as F
from . import ingredients as ING
from . import pizza as PZ
from . import scene as S
from .config import Config

SCHEMA = "pizza_vision.observation/v1"
HOLD_S = 10.0  # keep reporting a last good estimate this long
SMOOTH_N = 5  # pizza centre/radius: median of this many recent detections
MOVE_MM = 6.0  # a jump larger than this means the pizza moved: no smoothing
DRIFT_EVERY = 15  # frames between camera-drift checks
DRIFT_LIMIT_PX = 4.0
DETECTION_FLOOR_MM = 1.0  # model error floor added to statistical fit errors
TARGET_NAMES = ("centre", "top", "bottom", "left", "right")
TARGET_DIRS = {
    "centre": (0.0, 0.0),
    "top": (0.0, 1.0),
    "bottom": (0.0, -1.0),
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
}
TARGET_DIR_TEXT = {
    "centre": None,
    "top": "+y, toward the robot",
    "bottom": "-y, toward the camera",
    "left": "-x, live-view left",
    "right": "+x, live-view right",
}


@dataclass
class _Held:
    value: dict
    t: float
    confidence: float


def _shift(pts, off) -> list:
    return np.round(np.asarray(pts, float) + off, 1).tolist()


@dataclass
class Perception:
    cfg: Config
    cal: calib.Calibration | None
    frame_id: int = 0
    _norm: F.ColourNorm | None = None
    _pizza: _Held | None = None
    _pizza_hist: list = field(default_factory=list)  # recent (cx, cy, r) detections
    _trays: dict = field(default_factory=dict)
    _drift: dict = field(default_factory=dict)
    _masks: dict = field(default_factory=dict)
    last_debug: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- helpers

    def _cam(self, shape):
        cam = self.cal.camera
        h, w = shape[:2]
        return cam if (cam.width, cam.height) == (w, h) else cam.scaled(w, h)

    def _static_masks(self, shape):
        """Workspace / colour-reference masks and the processing crop, cached per image size."""
        if self._masks.get("shape") != shape[:2]:
            cam = self._cam(shape)
            sc = self.cfg.scene
            ws = S.table_rects_mask(
                cam,
                [
                    (
                        sc.workspace_x_mm[0],
                        sc.workspace_y_mm[0],
                        sc.workspace_x_mm[1],
                        sc.workspace_y_mm[1],
                    )
                ],
                shape,
            )
            if sc.exclude_mm:
                ws[S.table_rects_mask(cam, sc.exclude_mm, shape) > 0] = 0
            ys, xs = np.nonzero(ws)
            m = 24
            x0, y0 = max(0, int(xs.min()) - m), max(0, int(ys.min()) - m)
            x1, y1 = min(shape[1], int(xs.max()) + m + 1), min(shape[0], int(ys.max()) + m + 1)
            arm_ws = ws.copy()  # where an arm counts as "in the workspace"
            if sc.robot_base_mm:
                arm_ws[S.table_rects_mask(cam, [sc.robot_base_mm], shape) > 0] = 0
            self._masks = {
                "shape": shape[:2],
                "white": S.table_rects_mask(cam, sc.white_reference_mm, shape),
                "roi": (x0, y0, x1, y1),
                "ws_crop": ws[y0:y1, x0:x1].copy(),
                "arm_ws_crop": arm_ws[y0:y1, x0:x1].copy(),
                "cam_crop": cam.cropped(x0, y0, x1 - x0, y1 - y0),
            }
        return self._masks

    def _pos_many(self, cam, px, z, det_sigma_mm) -> list[dict]:
        """Position records: pixel, table mm with combined 1-sigma, robot (unregistered).

        `px` are full-frame pixels. sigma_mm combines the detection sigma (fit statistics +
        model floor) with the calibration's own uncertainty at that pixel, per table axis.
        """
        px = np.asarray(px, float).reshape(-1, 2)
        n = len(px)
        if n == 0:
            return []
        z = np.broadcast_to(np.asarray(z, float), (n,))
        det = np.broadcast_to(np.asarray(det_sigma_mm, float), (n,))
        out = []
        for zz in np.unique(z):  # backprojection is per plane height
            idx = np.flatnonzero(z == zz)
            P = cam.backproject(px[idx], zz)
            cal_s = np.nan_to_num(cam.calibration_sigma_mm(px[idx], zz), nan=0.0)
            mm_px = cam.mm_per_px(px[idx], zz).mean(axis=1)
            for j, i in enumerate(idx):
                tot = np.sqrt(det[i] ** 2 + cal_s[j] ** 2)
                out.append(
                    (
                        i,
                        {
                            "px": [round(float(px[i, 0]), 1), round(float(px[i, 1]), 1)],
                            "sigma_px": round(float(det[i] / max(1e-6, mm_px[j])), 2),
                            "table_mm": [round(float(v), 1) for v in P[j]]
                            if np.isfinite(P[j]).all()
                            else None,
                            "sigma_mm": [round(float(v), 1) for v in tot],
                            "sigma_detection_mm": round(float(det[i]), 1),
                            "sigma_calibration_mm": [round(float(v), 1) for v in cal_s[j]],
                            "robot_mm": None,
                        },
                    )
                )
        return [rec for _, rec in sorted(out, key=lambda a: a[0])]

    def _pos(self, cam, px, z, det_sigma_mm: float) -> dict:
        return self._pos_many(cam, px, z, det_sigma_mm)[0]

    def _pos_from_table(self, cam, xyz, det_sigma_mm: float) -> dict:
        px = cam.project(np.asarray(xyz, float)[None])[0]
        rec = self._pos(cam, px, xyz[2], det_sigma_mm)
        rec["table_mm"] = [round(float(v), 1) for v in xyz]
        return rec

    # ---------------------------------------------------------------- main

    def observe(self, frame: np.ndarray, t: float | None = None) -> dict:
        t0 = time.perf_counter()
        t = time.time() if t is None else t
        self.frame_id += 1
        h, w = frame.shape[:2]
        obs = {
            "schema": SCHEMA,
            "frame_id": self.frame_id,
            "timestamp": round(t, 3),
            "image": {"width": w, "height": h, "camera": self.cfg.camera.device},
            "robot_motion_enabled": False,
            "frames": {
                "px": "image pixels, u right, v down, origin top-left",
                "table_mm": "origin cross R; +x right in the live view; +y toward the "
                "robot (F->R); +z up from the table",
                "robot_mm": "not registered yet - always null",
            },
            "missing": [],
            "warnings": [],
        }
        if self.cal is None:
            obs["calibration"] = {"status": "uncalibrated"}
            obs["warnings"].append("no calibration file: run `pizza-vision calibrate`")
            return self._uncalibrated(frame, obs, t0)
        cam = self._cam(frame.shape)
        sc = self.cfg.scene
        M = self._static_masks(frame.shape)
        x0, y0, x1, y1 = M["roi"]
        off = np.array([x0, y0], float)
        camc, ws = M["cam_crop"], M["ws_crop"]
        crop = frame[y0:y1, x0:x1]

        # colour normalisation (reference patches may lie outside the crop) and lighting status
        self._norm = F.colour_norm(frame, M["white"], self._norm)
        norm = self._norm.apply(crop)
        hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(norm, cv2.COLOR_BGR2LAB)
        light = self._lighting_status(self._norm)
        obs["lighting"] = {
            "status": light,
            "white_reference_raw_bgr": [round(float(v), 1) for v in self._norm.white_bgr],
            "gains": [round(float(v), 3) for v in self._norm.gains],
            "reference_clipped": round(self._norm.clipped, 3),
        }
        if light != "ok":
            obs["warnings"].append(
                f"lighting: {light} - colour labels held, geometry still measured"
            )

        # robot arm (the main occluder); its fixed base does not count as "in the workspace"
        arm = S.arm_mask(hsv, M["arm_ws_crop"])
        obs["arm"] = {
            "visible_in_workspace": bool(arm.fraction_in_workspace > 0.003),
            "workspace_fraction": round(arm.fraction_in_workspace, 4),
            "bbox_px": [arm.bbox_px[0] + x0, arm.bbox_px[1] + y0, arm.bbox_px[2], arm.bbox_px[3]]
            if arm.bbox_px
            else None,
            "lowest_point_px": _shift(arm.tip_px, off) if arm.tip_px else None,
        }

        # calibration + camera drift. A cross under the arm is no evidence: the resting gripper
        # sits next to cross R and made its detection flicker past the limit (false "moved").
        if self.frame_id % DRIFT_EVERY == 1 or not self._drift:
            self._drift = calib.drift_px(self.cal, frame)
        covered = []
        if obs["arm"]["bbox_px"]:
            bx, by, bw, bh = obs["arm"]["bbox_px"]
            covered = [n for n, m in self.cal.marks.items() if "px" in m
                       and bx - 25 <= m["px"][0] <= bx + bw + 25 and by - 25 <= m["px"][1] <= by + bh + 25]
        moved = any(v is not None and v > DRIFT_LIMIT_PX for n, v in self._drift.items() if n not in covered)
        obs["calibration"] = {
            "status": self.cal.status,
            "created": self.cal.created,
            "expected_error_mm": self.cal.expected_error_mm.get("workspace_rms"),
            "mark_drift_px": self._drift,
            "marks_near_arm": covered,
            "camera_moved": bool(moved),
        }
        if moved:
            obs["warnings"].append("tape crosses moved in the image: camera bumped? recalibrate")

        # pizza
        pizza = self._observe_pizza(cam, camc, off, hsv, lab, arm, ws, t)
        if light != "ok" and pizza["detected_this_frame"]:
            # geometry still works in bad light, but measured errors grow (docs/TESTING.md)
            pizza = dict(
                pizza,
                confidence=round(pizza["confidence"] * 0.5, 3),
                reason=f"lighting {light}: outline less reliable",
            )
        obs["pizza"] = pizza
        if pizza["status"] == "missing":
            obs["missing"].append("pizza")

        # placement targets
        arm_full = np.zeros(frame.shape[:2], np.uint8)
        arm_full[y0:y1, x0:x1] = arm.mask
        obs["targets"] = self._targets(cam, pizza, arm_full)
        obs["missing"] += [f"target:{tg['name']}" for tg in obs["targets"] if not tg["valid"]]

        # trays and pieces (crop coordinates inside, full-frame pixels in the output)
        tex = F.local_std(lab[..., 0], 7)
        T = S.pixel_types(lab, tex)
        search = ws.copy()
        pizza_inner = pizza_outer = None
        if pizza["status"] != "missing":
            c, r = np.array(pizza["centre"]["table_mm"][:2]), pizza["radius_mm"]
            pizza_outer = np.zeros(ws.shape, np.uint8)
            cv2.fillPoly(
                pizza_outer,
                [np.round(camc.circle_px(c, r + 12, sc.pizza_edge_height_mm, 90)).astype(np.int32)],
                255,
            )
            search[pizza_outer > 0] = 0
            pizza_inner = np.zeros(ws.shape, np.uint8)
            cv2.fillPoly(
                pizza_inner,
                [
                    np.round(camc.circle_px(c, 0.78 * r, sc.pizza_surface_height_mm, 90)).astype(
                        np.int32
                    )
                ],
                255,
            )
        colour_ok = light == "ok"
        trays, cands, pieces = {}, [], []
        if colour_ok:  # outside the validated light range labels are held, not re-guessed
            prev = {
                k: np.array(h.value["pick_point"]["px"]) - off
                for k, h in self._trays.items()
                if h.value.get("pick_point") and t - h.t < 60.0
            }
            trays, cands = ING.find_trays(
                T, search, arm.mask, camc, list(sc.ingredients), sc.tray_content_height_mm, prev
            )
            polys = [tr.polygon_px for tr in trays.values()]
            polys += [
                np.array(h.value["polygon_px"]) - off
                for k, h in self._trays.items()
                if k not in trays and h.value.get("polygon_px") and t - h.t <= HOLD_S
            ]
            piece_search = ws if pizza_inner is None else cv2.bitwise_or(search, pizza_inner)
            pieces = ING.find_pieces(
                T,
                piece_search,
                arm.mask,
                camc,
                pizza_inner,
                pizza_outer,
                polys,
                sc.pizza_surface_height_mm,
            )
        obs["trays"] = self._trays_out(
            cam, off, trays, arm_full, t, None if colour_ok else f"lighting {light}"
        )
        obs["missing"] += [
            f"tray:{tr['ingredient']}" for tr in obs["trays"] if tr["status"] == "missing"
        ]
        obs["pieces"] = self._pieces_out(cam, off, pieces, obs["targets"])
        obs["pieces_status"] = "ok" if colour_ok else f"not evaluated: lighting {light}"
        obs["cheese_on_pizza_mm2"] = (
            None
            if (pizza_inner is None or not colour_ok)
            else round(ING.cheese_coverage_mm2(T, pizza_inner, camc, sc.pizza_surface_height_mm), 0)
        )
        for tg in obs["targets"]:
            if tg["valid"]:
                near = [
                    p
                    for p in obs["pieces"]
                    if p["location"] == "pizza"
                    and p.get("nearest_target") == tg["name"]
                    and p["distance_to_target_mm"] is not None
                    and p["distance_to_target_mm"] < 30
                ]
                tg["occupied_by"] = [p["ingredient"] for p in near] or None
        obs["latency_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        self.last_debug = {
            "cam": cam,
            "arm_mask": arm_full,
            "trays": trays,
            "candidates": cands,
            "pieces": pieces,
            "roi": M["roi"],
            "norm_crop": norm,
        }
        return obs

    @staticmethod
    def _lighting_status(n: F.ColourNorm) -> str:
        """Is the light inside the range where colour rules were validated?"""
        if not n.ok:
            return "no_white_reference"
        w = n.white_bgr
        if n.clipped > 0.5:
            return "overexposed"
        if float(np.mean(w)) < 100:  # auto exposure normally keeps the table near 150
            return "too_dark"
        if float(w.min()) / max(float(w.max()), 1.0) < 0.55:
            return "strong_colour_cast"
        return "ok"

    # ---------------------------------------------------------------- pizza

    def _observe_pizza(self, cam, camc, off, hsv, lab, arm, ws, t) -> dict:
        sc = self.cfg.scene
        seed = None
        if self._pizza is not None and t - self._pizza.t < 2.0:
            seed = np.array(self._pizza.value["centre"]["table_mm"][:2])
        else:
            s = PZ.sauce_seed(hsv, ws)
            if s is not None:
                seed = camc.backproject(np.array([s[0]]), sc.pizza_surface_height_mm)[0, :2]
        fit = None
        # radius window from the configured diameter uncertainty; its lower end stays clear
        # of the inner sauce->crust edge (~15-25 mm inside the outer edge)
        sr = sc.pizza_diameter_sigma_mm / 2
        r_range = (-max(12.0, 2.5 * sr + 2.0), max(20.0, 3.0 * sr + 5.0))
        if seed is not None and np.isfinite(seed).all():
            ef = PZ.edge_field(lab)
            fit = PZ.fit_pizza(
                camc,
                ef,
                arm.mask,
                seed,
                sc.pizza_diameter_mm / 2,
                sc.pizza_edge_height_mm,
                40.0 if self._pizza is None else 30.0,
                r_range,
            )
            if fit is None and self._pizza is not None:  # tracked seed failed: retry from sauce
                s = PZ.sauce_seed(hsv, ws)
                if s is not None:
                    seed2 = camc.backproject(np.array([s[0]]), sc.pizza_surface_height_mm)[0, :2]
                    fit = PZ.fit_pizza(
                        camc,
                        ef,
                        arm.mask,
                        seed2,
                        sc.pizza_diameter_mm / 2,
                        sc.pizza_edge_height_mm,
                        40.0,
                        r_range,
                    )
        good = (
            fit is not None
            and fit.visible_frac >= 0.25
            and fit.support_frac >= 0.45
            and abs(2 * fit.radius_mm - sc.pizza_diameter_mm)
            <= 2.5 * sc.pizza_diameter_sigma_mm + 15
        )
        if good:
            sd = np.sqrt(np.clip(np.diag(fit.cov_mm), 0, None))
            det = float(np.hypot(sd[0], sd[1]) / np.sqrt(2) + DETECTION_FLOOR_MM)
            conf = float(np.clip(fit.support_frac * min(1.0, fit.visible_frac / 0.6), 0, 1))
            # robust temporal filter: median of recent detections unless the pizza moved
            raw = np.r_[fit.centre_mm, fit.radius_mm]
            if (
                self._pizza_hist
                and np.linalg.norm(raw[:2] - np.median(self._pizza_hist, axis=0)[:2]) > MOVE_MM
            ):
                self._pizza_hist = []
            self._pizza_hist = (self._pizza_hist + [raw])[-SMOOTH_N:]
            cx, cy, r = np.median(self._pizza_hist, axis=0) if len(self._pizza_hist) >= 3 else raw
            centre_xyz = np.r_[cx, cy, sc.pizza_surface_height_mm]
            out = {
                "status": "ok" if fit.visible_frac >= 0.85 else "partially_occluded",
                "detected_this_frame": True,
                "confidence": round(conf, 3),
                "age_s": 0.0,
                "centre": self._pos_from_table(cam, centre_xyz, det),
                "centre_raw_table_mm": [round(float(v), 1) for v in fit.centre_mm],
                "smoothed_over": len(self._pizza_hist) if len(self._pizza_hist) >= 3 else 1,
                "radius_mm": round(float(r), 1),
                "radius_sigma_mm": round(float(sd[2]) + 1.0, 1),
                "diameter_mm": round(2 * float(r), 1),
                "outline_px": np.round(
                    cam.circle_px((cx, cy), r, sc.pizza_edge_height_mm, 36), 1
                ).tolist(),
                "edge_points_px": _shift(fit.edge_px[fit.inlier], off),
                "visible_fraction": round(fit.visible_frac, 3),
                "edge_support": round(fit.support_frac, 3),
                "outline_rms_mm": round(fit.resid_rms_mm, 2),
                "reason": None,
            }
            self._pizza = _Held(out, t, conf)
            return out
        reason = (
            "no tomato-red seed region in the workspace"
            if seed is None
            else (
                "outline not found"
                if fit is None
                else f"outline unreliable (visible {fit.visible_frac:.0%}, "
                f"edge support {fit.support_frac:.0%}, diameter {2 * fit.radius_mm:.0f} mm)"
            )
        )
        if self._pizza is not None and t - self._pizza.t <= HOLD_S:
            age = t - self._pizza.t
            out = dict(self._pizza.value)
            out.update(
                {
                    "status": "held",
                    "detected_this_frame": False,
                    "age_s": round(age, 2),
                    "confidence": round(self._pizza.confidence * max(0.0, 1 - age / HOLD_S), 3),
                    "edge_points_px": [],
                    "reason": reason,
                }
            )
            return out
        self._pizza = None
        self._pizza_hist = []
        return {
            "status": "missing",
            "detected_this_frame": False,
            "confidence": 0.0,
            "age_s": None,
            "centre": None,
            "centre_raw_table_mm": None,
            "smoothed_over": 0,
            "radius_mm": None,
            "radius_sigma_mm": None,
            "diameter_mm": None,
            "outline_px": None,
            "edge_points_px": [],
            "visible_fraction": None,
            "edge_support": None,
            "outline_rms_mm": None,
            "reason": reason,
        }

    # ---------------------------------------------------------------- targets

    def _targets(self, cam, pizza, arm_full) -> list[dict]:
        sc = self.cfg.scene
        out = []
        for name in TARGET_NAMES:
            rec = {
                "name": name,
                "direction": TARGET_DIR_TEXT[name],
                "valid": False,
                "status": "missing",
                "px": None,
                "table_mm": None,
                "sigma_mm": None,
                "robot_mm": None,
                "offset_mm": None,
                "occluded_by_arm": None,
                "occupied_by": None,
                "reason": None,
            }
            if pizza["status"] == "missing":
                rec["reason"] = "pizza missing"
                out.append(rec)
                continue
            c = np.array(pizza["centre"]["table_mm"])
            d = sc.target_offset_fraction * pizza["radius_mm"]
            dx, dy = TARGET_DIRS[name]
            xyz = c + np.array([dx * d, dy * d, 0.0])
            det = pizza["centre"]["sigma_detection_mm"] + (
                0.0 if name == "centre" else sc.target_offset_fraction * pizza["radius_sigma_mm"]
            )
            pos = self._pos_from_table(cam, xyz, det)
            u, v = (int(round(x)) for x in pos["px"])
            occl = bool(
                0 <= v < arm_full.shape[0] and 0 <= u < arm_full.shape[1] and arm_full[v, u] > 0
            )
            rec.update({k: pos[k] for k in ("px", "table_mm", "sigma_mm", "robot_mm")})
            rec.update(
                {
                    "valid": True,
                    "status": pizza["status"],
                    "offset_mm": round(d, 1),
                    "occluded_by_arm": occl,
                }
            )
            out.append(rec)
        return out

    # ---------------------------------------------------------------- trays

    def _trays_out(
        self, cam, off, trays, arm_full, t, skipped_reason: str | None = None
    ) -> list[dict]:
        sc = self.cfg.scene
        out = []
        for k in sc.ingredients:
            tr = trays.get(k)
            if tr is not None:
                size = np.sqrt(max(tr.area_mm2, 1.0))
                det = max(3.0, 0.08 * size)
                conf = float(
                    np.clip(
                        min(1.0, tr.score)
                        * (1 - 0.5 * min(1.0, tr.runner_up[1] / max(tr.score, 1e-6))),
                        0,
                        1,
                    )
                )
                status = "partially_occluded" if tr.occluded_frac > 0.15 else "ok"
                centre, pick = self._pos_many(
                    cam,
                    [tr.centre_px + off, tr.pick_px + off],
                    [0.0, sc.tray_content_height_mm],
                    det,
                )
                rec = {
                    "ingredient": k,
                    "status": status,
                    "detected_this_frame": True,
                    "confidence": round(conf, 3),
                    "age_s": 0.0,
                    "centre": centre,
                    "pick_point": pick,
                    "polygon_px": _shift(tr.polygon_px, off),
                    "area_mm2": round(tr.area_mm2, 0),
                    "content_mm2": round(tr.content_mm2, 0),
                    "score": round(tr.score, 3),
                    "runner_up": {
                        "ingredient": tr.runner_up[0],
                        "score": round(tr.runner_up[1], 3),
                    },
                    "reason": None,
                }
                self._trays[k] = _Held(rec, t, conf)
                out.append(rec)
                continue
            held = self._trays.get(k)
            if held is not None and t - held.t <= HOLD_S:
                age = t - held.t
                occluded = self._polygon_occluded(held.value["polygon_px"], arm_full)
                rec = dict(held.value)
                rec.update(
                    {
                        "status": "held",
                        "detected_this_frame": False,
                        "age_s": round(age, 2),
                        "confidence": round(held.confidence * max(0.0, 1 - age / HOLD_S), 3),
                        "reason": skipped_reason
                        or (
                            "covered by the arm"
                            if occluded > 0.2
                            else "not detected in this frame (empty, moved or changed?)"
                        ),
                    }
                )
                out.append(rec)
                continue
            self._trays.pop(k, None)
            out.append(
                {
                    "ingredient": k,
                    "status": "missing",
                    "detected_this_frame": False,
                    "confidence": 0.0,
                    "age_s": None,
                    "centre": None,
                    "pick_point": None,
                    "polygon_px": None,
                    "area_mm2": None,
                    "content_mm2": None,
                    "score": None,
                    "runner_up": None,
                    "reason": skipped_reason
                    or "no tray with this ingredient found in the workspace",
                }
            )
        return out

    @staticmethod
    def _polygon_occluded(poly, arm_mask) -> float:
        m = np.zeros(arm_mask.shape, np.uint8)
        cv2.fillPoly(m, [np.round(np.array(poly)).astype(np.int32)], 255)
        n = np.count_nonzero(m)
        return float(np.count_nonzero(m & arm_mask)) / n if n else 0.0

    # ---------------------------------------------------------------- pieces

    def _pieces_out(self, cam, off, pieces, targets) -> list[dict]:
        tg = [(x["name"], np.array(x["table_mm"][:2])) for x in targets if x["valid"]]
        sc = self.cfg.scene
        zs = [
            sc.pizza_surface_height_mm
            if p.location == "pizza"
            else (sc.tray_content_height_mm if p.location == "tray" else 3.0)
            for p in pieces
        ]
        poss = self._pos_many(
            cam,
            [p.centre_px + off for p in pieces],
            zs,
            [max(2.0, 0.15 * p.diameter_mm) for p in pieces],
        )
        out = []
        for p, pos in zip(pieces, poss):
            rec = {
                "ingredient": p.ingredient,
                "location": p.location,
                "centre": pos,
                "diameter_mm": round(p.diameter_mm, 1),
                "confidence": p.confidence,
                "nearest_target": None,
                "distance_to_target_mm": None,
            }
            if p.location == "pizza" and tg and pos["table_mm"] is not None:
                xy = np.array(pos["table_mm"][:2])
                name, dist = min(
                    ((n, float(np.linalg.norm(xy - c))) for n, c in tg), key=lambda a: a[1]
                )
                rec["nearest_target"], rec["distance_to_target_mm"] = name, round(dist, 1)
            out.append(rec)
        return out

    # ---------------------------------------------------------------- no calibration

    def _uncalibrated(self, frame, obs, t0) -> dict:
        """Pixel-only pizza so the live view still shows something before calibrating."""
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
        full = np.full(frame.shape[:2], 255, np.uint8)
        s = PZ.sauce_seed(hsv, full)
        fitted = PZ.fit_pizza_uncalibrated(lab, s[0], s[1], None) if s else None
        if fitted:
            (cx, cy), (a, b), ang = fitted[0]
            obs["pizza"] = {
                "status": "ok",
                "detected_this_frame": True,
                "confidence": 0.5,
                "centre": {
                    "px": [round(cx, 1), round(cy, 1)],
                    "table_mm": None,
                    "robot_mm": None,
                    "sigma_mm": None,
                },
                "ellipse_px": {"axes": [round(a, 1), round(b, 1)], "angle_deg": round(ang, 1)},
                "reason": "uncalibrated: pixels only",
            }
        else:
            obs["pizza"] = {
                "status": "missing",
                "centre": None,
                "reason": "not found (uncalibrated)",
            }
            obs["missing"].append("pizza")
        obs["targets"], obs["trays"], obs["pieces"] = [], [], []
        obs["missing"] += [f"target:{n}" for n in TARGET_NAMES]
        obs["missing"] += [f"tray:{k}" for k in self.cfg.scene.ingredients]
        obs["latency_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        return obs
