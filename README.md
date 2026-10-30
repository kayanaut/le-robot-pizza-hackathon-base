# Pizza vision: overhead perception for the SO-101 pizza station

Finds the pizza, its five placement targets, the four ingredient trays and loose ingredient
pieces in the fixed overhead camera, and publishes them as structured observations a robot
controller can consume. **It never talks to the robot**: no serial port is opened, and every
observation carries `"robot_motion_enabled": false`.

![live view](https://github.com/kayanaut/le-robot-pizza-hackathon-base-computer-vision/raw/5196c30b0e65b45a5b23446cf5e1e85a7ebd1cb8/docs/img/live_view.jpg)

Status (2026-10-25):

| Part                                        | State                                                                                                          |
| ------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Live preview + JSON feed                    | working, ~8 fps, ~120 ms latency at 1280x720                                                                   |
| Pizza boundary, centre, 5 targets           | working; centre within 2 mm of hand-marked references on real frames (see [Accuracy](#accuracy))                |
| Trays (salami, mushrooms, cucumber, cheese) | working; labels correct in 100 % of tested frames with normal light                                            |
| Pieces outside trays (on pizza / dropped)   | working on semi-synthetic tests only; needs a real test with toppings                                          |
| Table calibration                           | **provisional** (about ±11 mm absolute); becomes "measured" (about ±3 mm) with 5 tape-measure readings |
| Robot base frame                            | **not registered**: `robot_mm` is always `null`                                                      |

## Quick start

```bash
cd le-robot-pizza-hackathon
uv sync                                  # numpy, opencv-python, scipy (Python >= 3.12)
uv run pizza-vision live                 # open http://127.0.0.1:8765
```

The page shows the annotated stream, the key numbers, a "save test frame" button, and pixel
coordinates under the mouse (click to copy). A controller polls
`http://127.0.0.1:8765/observation.json`. `--host 0.0.0.0` shares it on the network (the venue
Wi-Fi is shared: only do this deliberately). Only one program can use the camera at a time:
stop `pizza-vision live` before `lerobot-record` and vice versa.

| Command                                         | What it does                                                                       |
| ----------------------------------------------- | ---------------------------------------------------------------------------------- |
| `pizza-vision live [--window] [--jsonl FILE]` | live view + `/observation.json`; optional OpenCV window, observation log         |
| `pizza-vision snapshot [--json]`              | one frame: prints positions, saves raw/annotated/JSON to `out/`                  |
| `pizza-vision calibrate`                      | camera-to-table calibration from the current view (see [Calibration](#calibration)) |
| `pizza-vision camera info\|save\|load\|restore`  | V4L2 settings; `save`/`load` snapshot them exactly                             |
| `pizza-vision capture LABEL --n 10`           | save raw frames to `testdata/frames/LABEL/` (live view not running)              |
| `pizza-vision evaluate`                       | accuracy against `testdata/references.json` -> `testdata/results/`             |
| `pizza-vision compare BEFORE_DIR AFTER_DIR`   | detected pizza/tray displacement between two frame sets                            |

## What is attached to this laptop

| Device                                   | Path                                                                                                           | Used                   |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ---------------------- |
| Overhead camera (Sonix "KD-USB Cameras") | `/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._KD-USB_Cameras_KD-USB_Cameras-video-index0` (`/dev/video4`) | yes, 1280x720 MJPG     |
| Wrist camera (Sonix "USB2.0_CAM1")       | `/dev/video2`                                                                                                | no                     |
| Laptop webcam                            | `/dev/video0`                                                                                                | no                     |
| Feetech/Waveshare bus (one SO-101 arm)   | `/dev/ttyACM0`                                                                                               | **never opened** |

The overhead camera is a wide-angle lens (about 108° horizontal, mild barrel distortion),
roughly 43 cm above the table at its front edge and tilted about 34° toward the robot (all
from the provisional calibration). Its settings are auto exposure and auto white balance, as
found (`config/camera_controls.json`); this package does not change them while running.

## Frames and directions

```
                 robot (SO-101 base)
                        |
            cheese  [R]=+  cucumber        R: tape cross in front of the robot base = origin
                   .-----.                 F: tape cross at the front edge of the kraft sheet
          salami  |   T   |  mushrooms
                  | L C R |    ---> +x     +x: right as seen from the camera (live-view right)
                  |   B   |                +y: from F toward R = toward the robot (live-view up)
                   '-----'                 +z: up from the table surface
                     [F]=+
                  camera stand
```

* `px`: pixels of the captured 1280x720 image, u right, v down, origin top-left.
* `table_mm`: the frame above, millimetres. Defined by the two tape crosses, not by the image,
  so it stays put if the camera is re-mounted and recalibrated.
* `robot_mm`: SO-101 base frame; `null` until the base is registered (see below).

**Placement targets** are defined in the table frame and move with the pizza:
`centre`, `top` (+y, toward the robot), `bottom` (-y, toward the camera), `left` (-x),
`right` (+x), each at 0.55 x the detected pizza radius from the centre (about 75 mm). That
keeps a 45 mm topping on the sauce, inside the crust. Because they are laid out in millimetres
and then projected, perspective cannot tilt them: "top" is always toward the robot, even though
the image is foreshortened. The placement height `z` is the configured sauce height (15 mm,
approximate).

## Observation output

One JSON object per frame (`/observation.json`, `--jsonl`, `snapshot --json`); full field
reference in [docs/OBSERVATION.md](https://github.com/kayanaut/le-robot-pizza-hackathon-base-computer-vision/blob/5196c30b0e65b45a5b23446cf5e1e85a7ebd1cb8/docs/OBSERVATION.md). In short:

* Every expected object is always present, with `status` = `ok`, `partially_occluded`, `held`
  (not seen this frame, last good estimate, `age_s` says how old) or `missing` (positions
  `null`, `reason` says why). `missing` also lists them, e.g. `["tray:mushrooms"]`.
* Every position gives `px` and, separately, `table_mm` with `sigma_mm` (1 sigma per axis):
  detection noise combined with the calibration's own uncertainty at that spot. `robot_mm` is
  `null`.
* Targets report `occluded_by_arm` and `occupied_by` (a detected piece within 30 mm).
* `lighting.status` other than `ok` (`too_dark`, `overexposed`, `strong_colour_cast`) means
  colour labels are held instead of re-guessed and the pizza's confidence is halved.
* `calibration.camera_moved` turns true if the tape crosses move more than 4 px in the image.

## Calibration

The camera model (focal length, one radial distortion term, pose) is fitted against the table
by one least-squares problem; the result and its covariance live in `config/calibration.json`.

**Now: provisional.** Without a tape measure it uses what the scene and the setup photos
(`hardware-setup-images/`, phone AR tape) already give: the two tape crosses (they define the
frame), the pizza outline with its 28 cm diameter (IMG_5163) and the kraft sheet's 38 cm
length along F->R (IMG_5165) for the scale, the right-angled far corner of the table and the
parallel factory edges of the kraft sheet for perspective, and long straight edges for lens
distortion. The photo values are treated as approximate (±10 and ±15 mm). Residuals are small
(crosses 0.0 px, straight edges 0.2-1.7 px, table corner 90.0°, sheet length within 5 mm of
the photo), and the photo's 13 cm cucumber tray reads 131 mm, but the scale still rests on
phone measurements: expected error ±11 mm RMS over the workspace, ±6 mm along y at the pizza.
Relative positions (targets around the pizza centre) are much better than that.

![calibration](https://github.com/kayanaut/le-robot-pizza-hackathon-base-computer-vision/raw/5196c30b0e65b45a5b23446cf5e1e85a7ebd1cb8/docs/img/calibration_overlay.jpg)

### Measurements needed

Only these. Measure cross centre to cross centre, in millimetres, with a tape measure:

1. **R-F**: distance between the two existing crosses. The calibration predicts 360 ± 11 mm;
   this single number fixes most of the scale error.
2. **Two side crosses.** Stick two new tape crosses on the white table where the camera sees
   them and nothing will cover them: **A** left of the salami tray and **B** right of the
   mushroom tray, both about halfway between R and F. Measure **A-R, A-F, B-R, B-F**. R, F and
   the camera line up, so without a mark off that line the calibration cannot pin down
   left-right scale and tilt; one side cross is the minimum (3 distances), two give a check.
3. **Pizza diameter**: across the outer crust, two perpendicular directions, with a tape
   (the photo's 28 cm is an AR estimate). It is the detector's size prior, and with 1-2
   measured it becomes an independent check of the calibration.
4. **Sauce height**: the top of the sauce above the table (placement height `z`, now a 15 mm
   guess).
5. **Robot base** (for `robot_mm`, next stage): distance from cross R to the centre of the
   base's pan axis, along the F->R line. The touch-point check below then verifies it.

Then add them to `config/station.toml`:

```toml
[marks.A]
px_hint = [424, 372]        # where A lands if put at about (-275, -175) mm; hover + click to copy
[marks.B]
px_hint = [960, 388]        # B at about (300, -175) mm
[measurements]                 # replace every 0.0 with your tape readings
distances_mm = [["R", "F", 0.0], ["A", "R", 0.0], ["A", "F", 0.0], ["B", "R", 0.0], ["B", "F", 0.0]]
pizza_diameter_mm = 0.0
pizza_diameter_sigma_mm = 3
```

and run `uv run pizza-vision calibrate` (stop `live` first; it needs the camera). With a
measured triangle of crosses the status becomes `measured`. Simulated with ±2 mm tape readings,
the expected workspace error (1 sigma RMS / max) is:

| Readings                              | Status      | Error          |
| ------------------------------------- | ----------- | -------------- |
| R-F, A-R, A-F, B-R, B-F (recommended) | measured    | 2.6 / 5.0 mm   |
| R-F, A-R, A-F                         | measured    | 4.5 / 10.7 mm  |
| R-F only                              | provisional | 6.7 / 12.4 mm  |
| none (today)                          | provisional | 10.6 / 18.9 mm |

If the camera is bumped (`camera_moved: true`), run `calibrate` again; the measurements stay
valid as long as the crosses stay.

## Accuracy

Measured on 120 real camera frames and 27 semi-synthetic frames; full report with method and
failure cases in [docs/TESTING.md](https://github.com/kayanaut/le-robot-pizza-hackathon-base-computer-vision/blob/5196c30b0e65b45a5b23446cf5e1e85a7ebd1cb8/docs/TESTING.md). Errors are against references marked by
hand on zoomed frames, so they measure the detector; the calibration's absolute error comes on
top (see above).

| Condition (real frames)                                       | Pizza found | Centre error median / max | Trays found per frame |
| ------------------------------------------------------------- | ----------- | ------------------------- | --------------------- |
| static scene, 30 frames                                       | 30/30       | 1.3 / 2.0 mm              | 120/120               |
| people moving around the table, 40 frames                     | 40/40       | 1.8 / 2.6 mm              | 157/160               |
| exposure x2, x4, low contrast, warm white balance (20 frames) | 20/20       | ≤ 3.0 mm                 | 77/80                 |
| very dark (exposure x0.2), flagged `too_dark`               | 5/5         | 5.9 / 10.1 mm             | held (by design)      |
| clipped, strong colour cast; flagged                          | 10/10       | ≤ 4.3 mm                 | held (by design)      |

Frame-to-frame jitter of the pizza centre: 0.2-0.4 mm (SD); most of the 1-2 mm is a constant
offset between detector and hand-marked reference. Semi-synthetic arm occlusion (real arm
pasted over pizza/trays): centre within 1.8 mm, covered trays held, covered targets flagged.
Semi-synthetic toppings (real slices pasted at the targets and on the sheet): 18/18 found with
correct ingredient, location and nearest target, median 2.8 mm. No false pieces on the bare
pizza in any frame.

## Ready for control integration / still open

Ready now (perception side):

* the JSON contract: statuses, explicit `missing`, pixel vs. table coordinates, 1-sigma per axis
* pizza centre/radius and the five targets, stable to under 0.5 mm frame to frame, robust to
  people moving and to partial arm occlusion (with `held`/`occluded_by_arm` when it is not)
* tray labels and pick points (`pick_point`, at the configured ingredient height), with a hold
  when the arm covers a tray
* camera-bump detection, lighting envelope detection

Still needed before the arm uses these numbers:

1. **Measured calibration** (readings above): absolute table accuracy goes from ±11 mm to about ±3 mm.
2. **Robot base registration**: a transform `robot_T_table`. Recommended: with torque off,
   guide the gripper tip by hand to touch R, F, A and B, read the joint angles (read-only), run
   forward kinematics and fit a rigid 2D transform plus height. Until then `robot_mm` stays null.
3. **Hands-on tests** that need someone at the table: real arm occlusion, physically shifted pizza
   and trays, room-light changes, real toppings on the pizza. Protocol and the commands to
   score them: [docs/TESTING.md](https://github.com/kayanaut/le-robot-pizza-hackathon-base-computer-vision/blob/5196c30b0e65b45a5b23446cf5e1e85a7ebd1cb8/docs/TESTING.md#hands-on-tests-still-to-run).
4. **Heights**: sauce height (placement z) and the crust silhouette, which may bias the centre
   by up to about 5 mm along y; resolve with the measured calibration (TESTING.md, "known biases").

## Configuration

`config/station.toml` holds the camera device, scene values (pizza size, heights, target
offset, workspace, exclusion zones, white reference patches), the tape crosses, measured
distances, and the edge hints for the provisional calibration. Comments in the file explain each
value. `config/calibration.json` is generated by `calibrate`.

## Repository map

```
pizza_vision/        package
  perception.py      frame -> observation (statuses, uncertainty, hold logic)
  pizza.py           pizza outline: circle-on-table search + robust fit
  ingredients.py     trays (per-ingredient blobs + assignment), pieces, fill levels
  scene.py           colour pixel types, arm mask, table-rectangle masks
  features.py        colour normalisation, tape-cross detector, edge tools
  calibration.py     camera<->table solver (provisional or measured), drift check
  geometry.py        camera model: pixels <-> table mm, covariance propagation
  server.py          live view + JSON over HTTP
  camera.py          V4L2 capture and controls
  evaluate.py        accuracy evaluation, compare
config/              station.toml, calibration.json (+ frame/overlay), camera_controls.json
testdata/            frames by scenario, references.json, results/
tools/               lighting sweep, semi-synthetic occlusion and topping generators
```

## Approach, briefly

Classical, calibrated computer vision, no learned model: the camera is fixed, the props are
known, and every decision can be inspected. The pizza is found as a circle lying on the table
(its projected outline must sit on image edges), so the crust's colour, nearly identical to the
kraft paper, does not matter, and occluded parts of the outline are simply skipped. Trays are
found by what they contain and labelled by one-to-one assignment. Colours are normalised to the
white table in every frame, so auto exposure and auto white balance drift do not move the
thresholds. A learned detector would need labelled data from this station and a GPU, and would
fail in less predictable ways; it can be added later behind the same JSON contract.
