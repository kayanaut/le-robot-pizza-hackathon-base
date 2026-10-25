# Observation reference (`pizza_vision.observation/v1`)

One JSON object per processed frame, from `GET /observation.json` (live view), one line per
frame with `pizza-vision live --jsonl FILE`, or `pizza-vision snapshot --json`. Python:

```python
from pizza_vision import config
from pizza_vision.calibration import Calibration
from pizza_vision.perception import Perception

cfg = config.load()
perception = Perception(cfg, Calibration.load(cfg.calibration_file))
obs = perception.observe(frame_bgr)        # one Perception per camera: it keeps tracking state
```

## Conventions

| Item | Meaning |
| --- | --- |
| `px` | `[u, v]` pixels of the captured image (`image.width` x `image.height`, 1280x720), u right, v down, origin top-left |
| `table_mm` | `[x, y, z]` mm. Origin: tape cross R in front of the robot base. +x: right as seen from the camera. +y: from cross F toward R, i.e. toward the robot. +z: up from the table |
| `robot_mm` | SO-101 base frame. **Always `null`** until the base is registered (README, "still open") |
| `sigma_mm` | 1-sigma uncertainty `[sx, sy]` of `table_mm`: detection and calibration combined per axis |
| `sigma_detection_mm` | detection part alone (fit statistics + 1 mm model floor) |
| `sigma_calibration_mm` | calibration part alone at that pixel, from the calibration covariance |
| `sigma_px` | detection sigma expressed in pixels |
| angles/directions | in the table frame, never in image axes |

Pixels and millimetres are never mixed in one field. `table_mm` may be `null` if a pixel is
above the horizon (cannot happen inside the workspace).

### Status values (pizza, targets, trays)

| `status` | Positions | Meaning |
| --- | --- | --- |
| `ok` | current frame | detected now, fully visible |
| `partially_occluded` | current frame | detected now; part hidden (arm). Still trustworthy, see `confidence` |
| `held` | last good frame | not reliably seen now (arm covers it, lighting out of range, one bad frame). `age_s` = age; `confidence` decays to 0 over 10 s; `reason` explains |
| `missing` | `null` | not available; `reason` explains. Also listed in top-level `missing` |

A controller should act only on `ok`/`partially_occluded`, or on `held` with a small `age_s`
when it knows why (for example its own arm is over the tray).

## Top level

| Field | Type | Notes |
| --- | --- | --- |
| `schema` | str | `pizza_vision.observation/v1` |
| `frame_id`, `timestamp` | int, float | per-process frame counter; capture time (Unix s) |
| `latency_ms` | float | processing time of this frame |
| `image` | object | `width`, `height`, `camera` device |
| `robot_motion_enabled` | bool | always `false`: this package never commands the robot |
| `missing` | list[str] | expected but unavailable: `pizza`, `target:<name>`, `tray:<ingredient>` |
| `warnings` | list[str] | human-readable: lighting out of range, camera moved, no calibration |
| `lighting` | object | `status`: `ok`, `too_dark`, `overexposed`, `strong_colour_cast`, `no_white_reference`; raw white reference and gains |
| `calibration` | object | `status` (`provisional`/`measured`/`uncalibrated`), `expected_error_mm` (workspace RMS, calibration only), `mark_drift_px` per cross (null = cross covered), `marks_near_arm` (crosses inside the arm's box: ignored for `camera_moved`; at rest the gripper sits next to R), `camera_moved` |
| `arm` | object | `visible_in_workspace` (fixed base excluded), `workspace_fraction`, `bbox_px`, `lowest_point_px` |
| `pizza` | object | below |
| `targets` | list | always 5 entries: centre, top, bottom, left, right |
| `trays` | list | always one entry per configured ingredient |
| `pieces` | list | loose pieces outside trays (on the pizza or dropped on the table) |
| `pieces_status` | str | `ok`, or why pieces were not evaluated (lighting) |
| `cheese_on_pizza_mm2` | float/null | shredded-cheese coverage on the sauce area; about 100 mm2 noise floor on a bare pizza |

## `pizza`

| Field | Notes |
| --- | --- |
| `status`, `detected_this_frame`, `confidence`, `age_s`, `reason` | see status table |
| `centre` | position record (`px`, `table_mm` at the sauce height z, `sigma_*`, `robot_mm`) |
| `centre_raw_table_mm` | this frame's fit before the temporal median (5 frames, reset when the pizza moves > 6 mm) |
| `smoothed_over` | how many frames the reported centre is a median of |
| `radius_mm`, `diameter_mm`, `radius_sigma_mm` | fitted circle at the crust outline height |
| `outline_px` | 36-point polygon of the fitted circle (for drawing) |
| `edge_points_px` | image edge points that support the fit (inliers) |
| `visible_fraction` | share of the outline not covered by the arm/out of view |
| `edge_support` | share of visible outline samples on a consistent edge |
| `outline_rms_mm` | how round the pizza is around the fitted circle (2-3 mm here) |

## `targets[]`

| Field | Notes |
| --- | --- |
| `name` | `centre`, `top` (+y, toward the robot), `bottom` (-y, toward the camera), `left` (-x), `right` (+x) |
| `direction` | the same as text |
| `valid`, `status` | `valid` false only when the pizza is missing; `status` mirrors the pizza's |
| `px`, `table_mm`, `sigma_mm`, `robot_mm` | target position (z = sauce height) |
| `offset_mm` | distance from the centre (0.55 x radius) |
| `occluded_by_arm` | the arm covers this target in the image right now |
| `occupied_by` | list of ingredients detected within 30 mm, or null |

## `trays[]`

| Field | Notes |
| --- | --- |
| `ingredient` | `salami`, `mushrooms`, `cucumber`, `cheese` (from `scene.ingredients`) |
| `status`, `detected_this_frame`, `confidence`, `age_s`, `reason` | see status table |
| `centre` | centroid of the tray contents, at table height |
| `pick_point` | centre of mass of this ingredient's pixels, at `tray_content_height_mm` (25 mm) |
| `polygon_px` | convex hull of the contents |
| `area_mm2` | hull area; `content_mm2`: visible ingredient area (a fill level, not a count) |
| `score`, `runner_up` | normalised share of this ingredient's pixels (about 1 for a full tray) and the next-best ingredient for the same blob |

## `pieces[]`

| Field | Notes |
| --- | --- |
| `ingredient` | `salami`, `cucumber` or `mushrooms` (cheese is reported as coverage instead) |
| `location` | `pizza` (on the sauce area) or `table` (dropped). Pieces inside trays are not listed: overlapping slices merge there |
| `centre` | position record (z = sauce height on the pizza, 3 mm on the table) |
| `diameter_mm`, `confidence` | equivalent diameter; shape-based confidence |
| `nearest_target`, `distance_to_target_mm` | for pieces on the pizza |

## Example (abbreviated)

```json
{
  "schema": "pizza_vision.observation/v1", "frame_id": 783, "timestamp": 1792883087.901,
  "image": {"width": 1280, "height": 720, "camera": "/dev/v4l/by-id/usb-Sonix_..._KD-USB_Cameras-video-index0"},
  "robot_motion_enabled": false, "missing": [], "warnings": [],
  "lighting": {"status": "ok", "white_reference_raw_bgr": [158.0, 155.0, 152.3], "gains": [1.266, 1.29, 1.314]},
  "calibration": {"status": "provisional", "expected_error_mm": 10.6,
                  "mark_drift_px": {"R": 0.19, "F": 0.15}, "camera_moved": false},
  "arm": {"visible_in_workspace": false, "workspace_fraction": 0.0003, "bbox_px": [623, 239, 66, 36]},
  "pizza": {
    "status": "ok", "detected_this_frame": true, "confidence": 0.906, "age_s": 0.0,
    "centre": {"px": [684.3, 371.0], "sigma_px": 1.24, "table_mm": [9.4, -172.9, 15.0],
               "sigma_mm": [1.6, 6.3], "sigma_detection_mm": 1.4,
               "sigma_calibration_mm": [0.7, 6.2], "robot_mm": null},
    "centre_raw_table_mm": [9.0, -172.9], "smoothed_over": 5,
    "radius_mm": 138.7, "diameter_mm": 277.3, "visible_fraction": 1.0, "edge_support": 0.906
  },
  "targets": [
    {"name": "top", "direction": "+y, toward the robot", "valid": true, "status": "ok",
     "px": [684.2, 313.8], "table_mm": [9.4, -96.6, 15.0], "sigma_mm": [2.3, 4.4],
     "robot_mm": null, "offset_mm": 76.3, "occluded_by_arm": false, "occupied_by": null}
  ],
  "trays": [
    {"ingredient": "salami", "status": "ok", "confidence": 0.998,
     "pick_point": {"px": [493.2, 413.5], "table_mm": [-176.1, -234.6, 25.0], "sigma_mm": [8.6, 10.1], "robot_mm": null},
     "area_mm2": 6760.0, "content_mm2": 6093.0, "score": 1.255,
     "runner_up": {"ingredient": "mushrooms", "score": 0.004}}
  ],
  "pieces": [], "pieces_status": "ok"
}
```

The larger `sigma_mm` along y (6.3 mm) is the provisional calibration's scale uncertainty;
the detection part is 1.4 mm. With a measured calibration the combined value drops to a few mm.

## Minimal controller loop (sketch)

```python
import json, time, urllib.request

def observe(url="http://127.0.0.1:8765/observation.json"):
    with urllib.request.urlopen(url, timeout=1) as r:
        return json.load(r)

while True:
    o = observe()
    if o["calibration"]["camera_moved"] or o["lighting"]["status"] != "ok":
        hold_robot(); continue                       # perception outside its tested envelope
    target = next(t for t in o["targets"] if t["name"] == "left")
    tray = next(t for t in o["trays"] if t["ingredient"] == "salami")
    if target["valid"] and tray["status"] in ("ok", "partially_occluded") \
            and target["robot_mm"] is not None:      # null until the base is registered
        plan_pick_and_place(tray["pick_point"]["robot_mm"], target["robot_mm"])
    time.sleep(0.1)
```
