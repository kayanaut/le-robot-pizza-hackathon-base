# Test report: pizza vision on the station camera

Date: 2026-10-25, AI Village station, overhead KD-USB camera at 1280x720. Reproduce everything
below with `uv run pizza-vision evaluate` (about 20 s); raw numbers are in
`testdata/results/evaluation.json`, annotated examples next to it.

## Summary

* On **real frames** of the static scene the pizza centre is within **2.0 mm** (max) of an
  independently hand-marked reference, frame-to-frame jitter is **0.2-0.4 mm**, and all four
  trays carry the right label in **100 %** of frames. People walking around the table do not
  change that much (max 2.6 mm, trays 157/160 frames).
* Global light changes produced with the camera's own exposure/gain/white-balance settings:
  pizza found in **every** frame; error stays at or below 3 mm while the light is in range.
  Outside the validated range (very dark, clipped, strong cast) the system **says so**
  (`lighting.status`), holds tray labels instead of guessing, and halves the pizza confidence;
  the worst pizza error there was 10 mm (very dark).
* Arm occlusion and toppings on the pizza could only be tested **semi-synthetically** (robot
  movement disabled, nothing placed): centre within 1.8 mm with the real arm pasted over it,
  covered trays held and covered targets flagged; 18/18 pasted slices found with the right
  ingredient, location and nearest target, median 2.8 mm.
* Not yet tested: real arm occlusion, physically shifted objects, room-light changes with real
  shadows, real toppings. Protocol below; it needs about 15 minutes at the table.
* Absolute accuracy in millimetres is limited by the **provisional calibration** (±11 mm RMS,
  scale from the setup photos' 28 cm pizza and 38 cm sheet), not by detection. Five
  tape-measure readings bring it to about ±3 mm (README, "Measurements needed").

## Test data

| Set | Frames | Real? | How |
| --- | --- | --- | --- |
| `baseline` | 30 | real | live view snapshots every 2 s over 1 min, static scene |
| `distractors_people` | 40 | real | the 40 largest scene changes caught by a background recorder over 30 min: people walking past, standing at the table, a hand reaching next to it |
| `lighting_*` (10 conditions) | 50 | real sensor frames | `tools/lighting_sweep.py`: exposure x0.2/x0.4/x2/x4, gain 80, white balance 2800 K/6500 K, dim+warm, low contrast; camera settings restored exactly afterwards (verified) |
| `semisynthetic_occlusion` | 9 | **semi-synthetic** | `tools/make_occlusion_composites.py`: the real arm cut from a frame, pasted over pizza centre/edges and each tray. No shadow, no perspective change |
| `semisynthetic_pieces` | 18 | **semi-synthetic** | `tools/make_piece_composites.py`: real salami/cucumber/mushroom slices cut from the trays, pasted at the 5 targets and on the sheet, physical size preserved |

The objects did not move during the captures, so one set of references serves all real frames.

## Method

**References** (`testdata/references.json`) were marked on one baseline frame by visual reading of
zoomed crops, independently of the detector: 36 points on the pizza's outer edge (contact line
on the near side and sides, top of the crust rim on the far side), the content centre and box
of each tray, and the two tape crosses. Marking was done by Claude, not a human annotator. A
first pass read absolute grid labels and was off by 5-12 px at three places (found when the
detector disagreed and the crops were inspected); the points were re-marked with per-point
crosshair tiles (1 px ticks). Uncertainty: ±1 px near side and sides, ±2.5 px on the
low-contrast far side.

**Metrics**

* pizza centre error: a circle is fitted to the reference points with the same camera model as
  the detector and compared in table millimetres. Calibration error cancels; this measures the
  detector. In pixels the same errors are about 1 px.
* outline agreement: mean distance from the reference points to the detected circle (px);
  includes the pizza's real non-roundness (2.4 mm RMS around its best circle).
* trays: detected in this frame at the right place (pick point within the marked tray box),
  and position correct including `held`.
* pieces: found with the right ingredient and location (pizza vs. table) within 15 mm of the
  pasted position.

## Results

Pizza and trays (one pipeline per scenario, frames in capture order, as live):

| Scenario | Light status | Pizza found | Centre err median / max (mm) | Raw (unsmoothed) max | Jitter SD x, y (mm) | Trays found this frame | Trays correct incl. held |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | ok | 30/30 | 1.29 / 1.99 | 2.51 | 0.23, 0.30 | 120/120 | 120/120 |
| distractors_people | ok | 40/40 | 1.75 / 2.60 | 5.58 | 0.19, 0.38 | 157/160 | 160/160 |
| lighting_auto | ok | 5/5 | 1.31 / 2.40 | 2.40 | 0.12, 0.67 | 20/20 | 20/20 |
| exposure x2 | ok | 5/5 | 2.78 / 2.99 | 2.99 | 0.08, 0.19 | 20/20 | 20/20 |
| exposure x4 | ok | 5/5 | 1.72 / 1.84 | 2.00 | 0.28, 0.05 | 20/20 | 20/20 |
| low contrast | ok | 5/5 | 2.39 / 2.40 | 2.58 | 0.17, 0.00 | 20/20 | 20/20 |
| white balance 2800 K | ok | 5/5 | 1.68 / 1.69 | 1.79 | 0.15, 0.12 | 17/20 | 19/20 |
| dim + warm | ok / too_dark | 5/5 | 0.27 / 0.61 | 1.21 | 0.24, 0.19 | 7/20 | 9/20 |
| exposure x0.4 | too_dark | 5/5 | 0.41 / 1.07 | 1.07 | 0.08, 0.46 | withheld | withheld |
| exposure x0.2 | too_dark | 5/5 | 5.90 / 10.11 | 10.11 | 0.04, 1.71 | withheld | withheld |
| white balance 6500 K | strong_colour_cast | 5/5 | 1.74 / 1.82 | 1.83 | 0.05, 0.06 | withheld | withheld |
| gain 80 (clipped) | overexposed | 5/5 | 4.18 / 4.30 | 4.43 | 0.18, 0.15 | withheld | withheld |
| semi-synthetic occlusion | ok | 9/9 | 0.98 / 1.83 | 3.53 | | 31/36 (rest held) | 36/36 |

Other measurements:

* Reported detection sigma for the pizza centre: 1.4 mm per axis; observed 2D errors median
  1.3-1.8 mm, max 2.6 mm, which is what a 1.4 mm per-axis sigma predicts. Most of it is a
  constant offset between detector and reference (jitter is 0.2-0.4 mm); the reference itself
  carries about 0.5-1 mm.
* Pizza diameter: 277 mm detected, 282 mm from the references (the references mark the outer
  contact line; the detector the strongest edge just inside it). Setup photo: 28 cm.
* Tray pick point to marked content centre: median 6-9 mm, max 14 mm (people frames 25 mm,
  cucumber). The two are defined differently (pixel centre of mass vs. an eyeballed box
  centre, ±6 px), and the trays are about 80x130 mm, so this is consistency, not a pick accuracy.
* False pieces on the bare pizza: 0 in all 120 real frames and the 9 occlusion composites.
  False "dropped" pieces on the table: 0 in baseline, 1 in the 40 people frames.
* Semi-synthetic pieces: 18/18 found, right ingredient and location, every piece matched to the
  right target; position error median 2.8 mm, max 7.6 mm (all errors above 5 mm are cucumber
  half-moons: centroid of the slice vs. the pasted disc centre).
* Live run on the final code and calibration, 965 consecutive frames: pizza 100 % `ok`; salami,
  mushrooms, cheese 100 %; cucumber 97.5 % (rest `held`); no warnings; one false piece in one
  frame; pizza centre SD 0.2 / 0.3 mm; latency median 120 ms, p95 138 ms, 7.5 fps.
* Calibration: crosses reproject to 0.0 px, straight edges 0.2-1.7 px RMS, table corner 90.0°,
  pizza outline 1.4 mm RMS around a circle, sheet length 375 mm vs. 380 mm in the photo; the
  photo's 13 cm cucumber tray reads 131 mm at its rim height. Simulated measured calibration
  (±2 mm tape readings): ±2.6 mm RMS with crosses A and B, ±4.5 mm with A only.
* Camera drift check: crosses found within 0.1-0.2 px of their calibrated position.

## Failure cases

Found and fixed while testing (kept here because they show where the method is fragile):

1. **Inner edge lock.** Under colour casts and in very dark frames the circle search snapped to
   the sauce/crust edge (diameter 238 mm, pizza then rejected as missing). Fix: an outline that
   has tomato-red sauce just inside it cannot be the rim (coarse search only), plus a radius
   window from the configured diameter uncertainty.
2. **Stale colour normalisation.** After an exposure jump the white reference kept old gains;
   clipped frames reused the previous lighting's gains. Fix: reset on a >10 % change, use
   clipped references as they are and report `overexposed`.
3. **Tray mislabels.** The camera stand's greenish printed tape scored as "cucumber" fractionally
   higher than the real cucumber tray. Fix: exclusion zone in `station.toml`. Adjacent cucumber
   and mushroom trays merged into one blob in one frame. Fix: per-ingredient clustering.
4. **Cucumber tray flicker** (55 % of live frames at one point): shaded rims split its contents
   into fragments below the minimum tray size. Fix: group nearby fragments; now 97.5 % live
   (the remaining frames report `held`).
5. **False "dropped" pieces**: the stand tape, and real slices on a tray rim just outside the
   contents' hull or in a momentarily held tray. Fix: larger tray margin, held trays count.

Still open, with the measured effect:

* **Very dark scene** (white table < 100/255 even after auto exposure): pizza error up to 10 mm,
  tray labels withheld. Flagged `too_dark`; a controller should pause.
* **Strong colour casts / clipping**: tray labels withheld (flagged). In normal operation the
  camera's auto white balance prevents casts this strong; they were forced with manual settings.
* **Warm light (2800 K)**: cucumber found in 2 of 5 frames, others fine.
* **Pieces inside full trays** are not counted: overlapping slices merge. Trays report a pick
  point and a visible area (`content_mm2`) instead.
* **Shredded cheese** is reported as coverage on the pizza, not as pieces; the bare pizza reads
  about 100 mm² (noise floor).
* **Arm shadows** were not part of any test (the pasted arm has none). The pizza fit skips
  outline samples under the arm mask, not under its shadow; a shadow lying across the crust
  edge could shift the outline locally. To check in the hands-on test.
* **Black servos** are only included in the arm mask when they are next to cyan parts.

Known biases (affect absolute numbers, not the comparisons above):

* **Provisional scale**: the calibration's scale rests on phone AR measurements from the setup
  photos: pizza 280 mm (±10) and kraft sheet 380 mm (±15).
* **Crust silhouette height**: the outline is modelled at 10 mm height everywhere, but the
  camera sees the crust's foot on the near side and its top on the far side. Modelling that
  (0 near to 15-25 mm far) moves the centre by 1-6 mm along -y and did *not* fit the
  references better, so it is left out; re-check once the calibration is measured and the
  crust height is known.

## Hands-on tests still to run

Robot movement stays disabled. Each step: run `uv run pizza-vision live`, open
http://127.0.0.1:8765, type the label into "save test frame", click save 5 times (1 s apart).

| # | Label | What to do | Pass if |
| --- | --- | --- | --- |
| 1 | `ref` | nothing (reference) | pizza `ok`, 4 trays `ok` |
| 2 | `pizza_y+20` | slide the pizza 20 mm toward the robot (ruler along the F-R line) | `compare ref pizza_y+20`: dy = 20 ± 3 mm, dx ≈ 0 |
| 3 | `pizza_x-20` | from 2, slide it 20 mm to the left | dx = -20 ± 3 mm from step 2 |
| 4 | `trays_shift` | move the salami tray 30 mm left and the mushroom tray 30 mm toward the camera | both found, labels right, `compare` shows the moves |
| 5 | `arm_over_pizza` | torque off (hold the arm!), move the follower by hand over the pizza centre, then over the left edge | pizza `ok`/`partially_occluded` and within 3 mm of 1; covered targets `occluded_by_arm` |
| 6 | `arm_over_tray` | hand-guide the gripper over each tray in turn | covered tray `held` (reason "covered by the arm"), others `ok` |
| 7 | `lights_half` / `shadow` | switch off part of the room lights; cast a shadow with a sheet of paper over half the pizza | `lighting.status` honest; pizza within 3 mm of 1 or flagged |
| 8 | `toppings` | put 1 salami, 1 cucumber, 1 mushroom slice on the top/left/right targets | 3 pieces `location: pizza`, `nearest_target` right, `occupied_by` set |
| 9 | `dropped` | put a slice on the kraft sheet next to the pizza | piece `location: table` |

Score the shifts with `uv run pizza-vision compare testdata/frames/ref testdata/frames/pizza_y+20`
(and so on). For occlusion and lighting, compare against `ref` the same way (expected
displacement 0). Steps 2-4 also make a good check of the calibration's scale: a 20 mm ruler move
should read 20 mm.

## Reproduce

```bash
uv run pizza-vision evaluate                      # all scenarios -> testdata/results/
uv run python tools/lighting_sweep.py --n 5       # new lighting frames (live view must run)
uv run python tools/make_occlusion_composites.py testdata/frames/baseline/<frame>.png
uv run python tools/make_piece_composites.py testdata/frames/baseline/<frame>.png
```
