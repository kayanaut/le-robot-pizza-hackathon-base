# Pizza vision: a camera-guided SO-101 arm that tops a pizza

![The SO-101 arm places a salami slice on the pizza](docs/media/pick-salami.gif)

*A supervised run: the arm takes a salami slice from its tray and places it on the pizza (episode 061057, about 5× speed).*

An overhead camera locates the pizza, its five placement targets and four ingredient trays to within about 2 mm. A supervised SO-101 robot arm uses those positions to put toppings on the pizza. I built both at a robot pizza hackathon in October 2026, with calibrated classical computer vision and no learned detector.

## Results

Measured on real camera frames and on 52 recorded robot runs on 25 October 2026.

| What | Result |
| --- | --- |
| Pizza centre | 1.3 mm median error and 2.0 mm max on 30 real frames; 2.6 mm max with people moving around the table |
| Ingredient trays | found in 120 of 120 static frames, with the right label in every normally lit frame |
| Live speed | about 8 frames per second and 120 ms latency at 1280x720 |
| Pick and place | 9 successes and 7 partial successes across cheese, salami, mushrooms and cucumber |
| Cheese, final recipe | 4 of 4 runs put cheese on the centre target |
| Debugging | 24 failure modes recorded with cause and fix; 15 fixed, 6 still open |
| MiniCPM-V A/B test | the classical checks alone delivered on 5 of 5 runs; with the model as a gate, on 1 of 4 |

The details are in [the pick-and-place findings](docs/FINDINGS.md), [the vision tests](docs/TESTING.md) and [the MiniCPM-V comparison](docs/MINICPM_COMPARISON.md).

## How it works

The camera package only observes; a separate, supervised demo moves the arm.

```mermaid
flowchart LR
    cam["Overhead camera<br/>1280x720"] --> vision["pizza-vision<br/>calibration and detection"]
    vision -->|"observation.json<br/>positions in mm, uncertainty"| demo["pick_demo.py<br/>plan, check, record"]
    wrist["Wrist camera"] --> demo
    demo -->|"joint commands"| arm["SO-101 arm"]
    demo --> episodes["Episodes<br/>frames, joints, events"]
    episodes --> out["Findings and<br/>LeRobot dataset"]
```

1. **Calibrate.** One least-squares fit against the table's tape crosses and known sizes maps image pixels to table millimetres. Every position carries its own uncertainty.
2. **Perceive.** The detector finds the pizza as a circle lying on the table, fitted to image edges, so the kraft-coloured crust does not matter. It finds trays by their contents and normalises every frame's colours to the white table.
3. **Serve.** Every frame becomes one JSON observation. The vision package never opens the robot's serial port, and every observation says `"robot_motion_enabled": false`.
4. **Act.** The pick demo touches the table first to measure its real height, then checks every pose with forward kinematics before moving. A lift check catches a lifted tray, and the wrist camera confirms a grasp before release.
5. **Learn.** Every run is recorded as an episode, failures included. The findings come from these recordings, which also export as a LeRobot dataset.

## What I learned

- **Calibrated classical vision was enough.** With a fixed camera and known props, edge-fitted geometry reached about 2 mm without training data, and every decision can be inspected.
- **Soft servos hide contact.** The SO-101's servos do not stall when the fingertip hits the table; their tracking lag grows instead. Contact detection therefore watches the lag.
- **A vision-language model made a weaker safety gate.** MiniCPM-V stopped runs on noisy answers and missed fine details, so the classical checks stayed in charge.
- **The operator is still the safety system.** Nothing detects a hand once the arm moves, so continuous hand monitoring is the next step.

## Tech stack

| Area | Tools |
| --- | --- |
| Vision | Python 3.12, OpenCV, NumPy, SciPy (least-squares calibration) |
| Cameras | USB overhead camera over V4L2 at 1280x720; wrist camera for grasp checks |
| Robot | SO-101 arm with Feetech servos, LeRobot, forward and inverse kinematics from the arm's URDF |
| Model | MiniCPM-V vision-language model, A/B tested as a pre-motion gate |
| Tooling | uv, Ruff, a browser live view with a JSON endpoint |

<img src="hardware-setup-images/IMG_5161.jpg" alt="The station from above: overhead camera, pizza, four ingredient trays and the SO-101 arm" width="360">

*The station: the overhead camera stand (top), the pizza with its four trays, and the SO-101 arm (bottom).*

## Run it

```bash
cd le-robot-pizza-hackathon
uv sync                                  # numpy, opencv-python, scipy (Python >= 3.12)
uv run pizza-vision live                 # open http://127.0.0.1:8765
```

The page shows the annotated stream, the key numbers, a "save test frame" button, and the pixel
under the mouse (click to copy). A controller polls `http://127.0.0.1:8765/observation.json`.
`--host 0.0.0.0` shares it on the network; the venue Wi-Fi is shared, so do this only on purpose.
Only one program can use the camera: stop `pizza-vision live` before `lerobot-record`, and the
other way round.

![live view](docs/img/live_view.jpg)

## Commands

| Command                                         | What it does                                                                       |
| ----------------------------------------------- | ---------------------------------------------------------------------------------- |
| `pizza-vision live [--window] [--jsonl FILE]` | live view + `/observation.json`; optional OpenCV window, observation log         |
| `pizza-vision snapshot [--json]`              | one frame: prints positions, saves raw/annotated/JSON to `out/`                  |
| `pizza-vision calibrate`                      | camera-to-table calibration from the current view (see [Calibration](#calibration)) |
| `pizza-vision camera info\|save\|load\|restore`  | V4L2 settings; `save`/`load` snapshot them exactly                             |
| `pizza-vision capture LABEL --n 10`           | save raw frames to `testdata/frames/LABEL/` (live view not running)              |
| `pizza-vision evaluate`                       | accuracy against `testdata/references.json` -> `testdata/results/`             |
| `pizza-vision compare BEFORE_DIR AFTER_DIR`   | detected pizza/tray displacement between two frame sets                            |

## The pick demo

`robot/pick_demo.py` picks one ingredient from its tray and places it on a pizza target, slowly,
with someone watching. It reads targets from the running live view, checks every pose with
forward kinematics before moving, and records each run, failures included, under
`robot/trials/`. Start with `--dry-run`, which plans and checks without moving anything; the
file's docstring lists the modes and the LeRobot environment it runs in.

Results from 25 Oct 2026 are in [docs/FINDINGS.md](docs/FINDINGS.md): cheese reached the centre
target in 4 of 4 runs, and salami slices are picked but not yet released reliably. Every
episode is listed in [docs/SUMMARY.md](docs/SUMMARY.md).

## Reference

<details>
<summary><b>Component status (25 Oct 2026)</b></summary>

| Part                                        | State                                                                                                          |
| ------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Live preview + JSON feed                    | working, ~8 fps, ~120 ms latency at 1280x720                                                                   |
| Pizza boundary, centre, 5 targets           | working; centre within 2 mm of hand-marked references on real frames (see [Accuracy](#accuracy))                |
| Trays (salami, mushrooms, cucumber, cheese) | working; labels correct in 100 % of tested frames with normal light                                            |
| Pieces outside trays (on pizza / dropped)   | working on semi-synthetic tests only; needs a real test with toppings                                          |
| Table calibration                           | **provisional** (about ±11 mm absolute); becomes "measured" (about ±3 mm) with 5 tape-measure readings |
| Robot base frame                            | registered for the pick demo (`robot/registration.json`); in this package `robot_mm` is still always `null` |

</details>

<details>
<summary><b>Frames and directions</b></summary>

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
* `table_mm`: the frame above, in millimetres. The two tape crosses define it, not the image, so
  it stays put when the camera is re-mounted and recalibrated.
* `robot_mm`: SO-101 base frame; `null` in this package.

**Placement targets** sit in the table frame and move with the pizza: `centre`, `top` (+y,
toward the robot), `bottom` (-y, toward the camera), `left` (-x), `right` (+x), each at 0.55 x
the detected pizza radius from the centre (about 75 mm). That keeps a 45 mm topping on the sauce,
inside the crust. The targets are laid out in millimetres and then projected, so perspective
cannot tilt them: "top" always points toward the robot, even in the foreshortened image. The
placement height `z` is the configured sauce height (15 mm, approximate).

</details>

<details>
<summary><b>Observation output</b></summary>

One JSON object per frame (`/observation.json`, `--jsonl`, `snapshot --json`). Every field is
described in [docs/OBSERVATION.md](docs/OBSERVATION.md). In short:

* Every expected object is always present, with `status` = `ok`, `partially_occluded`, `held`
  (not seen this frame; last good estimate, and `age_s` says how old) or `missing` (positions
  `null`, `reason` says why). `missing` also lists them, e.g. `["tray:mushrooms"]`.
* Every position gives `px` and, separately, `table_mm` with `sigma_mm` (1 sigma per axis): the
  detection noise combined with the calibration's own uncertainty at that spot. `robot_mm` is
  `null`.
* Targets report `occluded_by_arm` and `occupied_by` (a detected piece within 30 mm).
* A `lighting.status` other than `ok` (`too_dark`, `overexposed`, `strong_colour_cast`) holds the
  colour labels instead of guessing again, and halves the pizza's confidence.
* `calibration.camera_moved` turns true if the tape crosses move more than 4 px in the image.

</details>

<details>
<summary><b>Calibration</b></summary>

## Calibration

One least-squares fit against the table gives the camera model (focal length, one radial
distortion term, pose); the result and its covariance live in `config/calibration.json`.

**Now: provisional.** Without a tape measure, the fit uses what the scene and the setup photos
(`hardware-setup-images/`, phone AR tape) already give:

* the two tape crosses, which define the frame;
* for the scale, the pizza outline with its 28 cm diameter (IMG_5163) and the kraft sheet's 38 cm
  length along F->R (IMG_5165);
* for perspective, the right-angled far corner of the table and the parallel factory edges of the
  kraft sheet;
* for lens distortion, long straight edges.

The photo values count as approximate (±10 and ±15 mm). Residuals are small (crosses 0.0 px,
straight edges 0.2-1.7 px, table corner 90.0°, sheet length within 5 mm of the photo), and the
photo's 13 cm cucumber tray reads 131 mm. But the scale still rests on phone measurements:
expect ±11 mm RMS over the workspace, ±6 mm along y at the pizza. Relative positions (targets
around the pizza centre) are much better than that.

![calibration](docs/img/calibration_overlay.jpg)

### Measurements needed

Only these. Measure cross centre to cross centre, in millimetres, with a tape measure:

1. **R-F**: the distance between the two existing crosses. The calibration predicts 360 ± 11 mm;
   this one number fixes most of the scale error.
2. **Two side crosses.** Stick two new tape crosses on the white table where the camera sees them
   and nothing will cover them: **A** left of the salami tray and **B** right of the mushroom
   tray, both about halfway between R and F. Measure **A-R, A-F, B-R, B-F**. R, F and the camera
   lie on one line, so without a mark off that line the calibration cannot pin down left-right
   scale and tilt. One side cross is the minimum (3 distances); two give a check.
3. **Pizza diameter**: across the outer crust, in two perpendicular directions (the photo's
   28 cm is an AR estimate). It is the detector's size prior, and once measured to 1-2 it
   becomes an independent check of the calibration.
4. **Sauce height**: the top of the sauce above the table (placement height `z`, now a 15 mm
   guess).
5. **Robot base**: the distance from cross R to the centre of the base's pan axis, along the
   F->R line.

Add them to `config/station.toml`:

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

Then stop `live` (calibrating needs the camera) and run `uv run pizza-vision calibrate`. With a
measured triangle of crosses the status becomes `measured`. Simulated with ±2 mm tape readings,
the expected workspace error (1 sigma RMS / max) is:

| Readings                              | Status      | Error          |
| ------------------------------------- | ----------- | -------------- |
| R-F, A-R, A-F, B-R, B-F (recommended) | measured    | 2.6 / 5.0 mm   |
| R-F, A-R, A-F                         | measured    | 4.5 / 10.7 mm  |
| R-F only                              | provisional | 6.7 / 12.4 mm  |
| none (today)                          | provisional | 10.6 / 18.9 mm |

If someone bumps the camera (`camera_moved: true`), run `calibrate` again; the measurements stay
valid as long as the crosses stay.

</details>

<details>
<summary><b>Accuracy</b></summary>

## Accuracy

Measured on 120 real camera frames and 27 semi-synthetic frames; the full report, with method and
failure cases, is in [docs/TESTING.md](docs/TESTING.md). The references were
marked by hand on zoomed frames, so these errors measure the detector; the calibration's absolute
error comes on top.

| Condition (real frames)                                       | Pizza found | Centre error median / max | Trays found per frame |
| ------------------------------------------------------------- | ----------- | ------------------------- | --------------------- |
| static scene, 30 frames                                       | 30/30       | 1.3 / 2.0 mm              | 120/120               |
| people moving around the table, 40 frames                     | 40/40       | 1.8 / 2.6 mm              | 157/160               |
| exposure x2, x4, low contrast, warm white balance (20 frames) | 20/20       | ≤ 3.0 mm                 | 77/80                 |
| very dark (exposure x0.2), flagged `too_dark`               | 5/5         | 5.9 / 10.1 mm             | held (by design)      |
| clipped, strong colour cast; flagged                          | 10/10       | ≤ 4.3 mm                 | held (by design)      |

The pizza centre jitters 0.2-0.4 mm (SD) from frame to frame; most of the 1-2 mm is a constant
offset between the detector and the hand-marked reference. With the real arm pasted over the
pizza and trays (semi-synthetic), the centre stays within 1.8 mm, covered trays are held and
covered targets flagged. With real slices pasted at the targets and on the sheet, the detector
found 18/18 with the right ingredient, location and nearest target (median 2.8 mm). It reported
no false pieces on the bare pizza in any frame.

![occlusion examples](docs/img/occlusion_examples.jpg)

Still open for the vision side: the measured calibration (above); hands-on tests with someone at
the table (real arm occlusion, a physically shifted pizza and trays, room-light changes, real
toppings), whose protocol is in [docs/TESTING.md](docs/TESTING.md#hands-on-tests-still-to-run); and the heights, since the sauce
height and the crust silhouette may bias the centre by up to about 5 mm along y.

</details>

<details>
<summary><b>Hardware</b></summary>

| Device                                   | Path                                                                                                           | Used                   |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ---------------------- |
| Overhead camera (Sonix "KD-USB Cameras") | `/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._KD-USB_Cameras_KD-USB_Cameras-video-index0` (`/dev/video4`) | yes, 1280x720 MJPG     |
| Wrist camera (Sonix "USB2.0_CAM1")       | `/dev/video2`                                                                                                | by the pick demo       |
| Laptop webcam                            | `/dev/video0`                                                                                                | no                     |
| Feetech/Waveshare bus (one SO-101 arm)   | `/dev/ttyACM0`                                                                                               | by the pick demo only; **never opened** by `pizza-vision` |

The overhead camera has a wide-angle lens (about 108° horizontal, mild barrel distortion), sits
roughly 43 cm above the table at its front edge, and tilts about 34° toward the robot (all from
the provisional calibration). It runs on auto exposure and auto white balance, as found
(`config/camera_controls.json`); this package does not change them while running.

</details>

<details>
<summary><b>Configuration and repository map</b></summary>

`config/station.toml` holds the camera device, the scene values (pizza size, heights, target
offset, workspace, exclusion zones, white reference patches), the tape crosses, the measured
distances, and the edge hints for the provisional calibration; comments in the file explain each
value. `calibrate` writes `config/calibration.json`.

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
docs/                findings, episode summary, MiniCPM-V comparison, tests, observation format
testdata/            frames by scenario, references.json, results/
tools/               lighting sweep, semi-synthetic occlusion and topping generators
robot/               pick demo, kinematics, base registration, trial recorder, dataset export
```

</details>

<details>
<summary><b>Approach</b></summary>

Classical, calibrated computer vision, with no learned model: the camera is fixed, the props are
known, and every decision can be inspected. The detector finds the pizza as a circle lying on the
table, whose projected outline must sit on image edges. So the crust's colour, nearly identical to
the kraft paper, does not matter, and occluded parts of the outline are skipped. Trays are found
by what they contain and labelled by one-to-one assignment. Every frame normalises colours to the
white table, so drift in auto exposure and auto white balance does not move the thresholds. A
learned detector would need labelled data from this station and a GPU, and would fail in less
predictable ways; it can come later, behind the same JSON contract.

</details>

## Credits and license

Built by [kayanaut](https://github.com/kayanaut) at a robot pizza hackathon in October 2026. The SO-101 arm comes from The Robot Studio and Hugging Face, and the LeRobot framework from Hugging Face.

Released under the [MIT license](LICENSE).
