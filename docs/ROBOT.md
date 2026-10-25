# Pick demo (SO-101): cheese and salami, with MiniCPM-V checks and training episodes

The first robot stage on top of `pizza_vision`: the arm takes shredded cheese or a salami
slice from its tray and puts it on a pizza target. What works and what fails, with evidence:
[FINDINGS.md](FINDINGS.md).

`robot/pick_demo.py` was called `cheese_demo.py` until salami was added. The camera gives the targets, a touch on the paper gives
the table height, and MiniCPM-V 4.5 (Nebius Token Factory) checks the scene before the arm
moves. Every run is saved as an episode, successful or not, so it can be reviewed and used
for training.

**Supervised demo only.** Someone stays at the arm, ready to cut the 12 V supply.

## Run it

```bash
cd le-robot-pizza-hackathon
uv run pizza-vision live --max-fps 3                  # terminal 1: camera + MiniCPM reasoner (3 fps is enough)
PY=~/Desktop/pizza_hackathon/le-robot-default/lerobot/.venv/bin/python
$PY robot/pick_demo.py --dry-run                      # plan + all checks, nothing moves
$PY robot/pick_demo.py --note "what you changed"      # one cheese episode (centre)
$PY robot/pick_demo.py --ingredient salami            # one salami slice (left target)
$PY robot/pick_demo.py --drop top                     # another placement target
$PY robot/pick_demo.py --no-vlm                       # without the MiniCPM calls
python3 robot/summarize_trials.py                     # refresh robot/trials/SUMMARY.md
uv run python tools/reaim_camera.py                   # after a camera bump, then restart live
```

**Stopping:** Ctrl-C, or `touch robot/STOP`. Either one makes the arm hold, retreat straight up
and go back to rest. Torque is switched off only once the arm is at rest; it would fall
otherwise. If rest cannot be reached, the arm holds and the log says so. Support it, then cut
the power.

## What one run does

1. **Targets from the camera:** the cheese tray's pick point and the placement target (table
   mm). If the camera moved, the lighting is off, or the tray or target is missing, the run
   stops before the arm connects.
2. **MiniCPM gate:** a scene check through `POST /reason`: no hand or object over the
   workspace, the cheese tray holds cheese, and the suggested plan is cheese → target.
   - The tray answer is a majority of up to 3 calls; the same tray once read "empty" 20 s
     after reading "cheese".
   - Any "something over the workspace" answer stops the run.
3. **Connect:** servo goals are synced to the present positions first; otherwise torque-on
   jumps to stale goals. Every planned pose and path is then checked with forward kinematics:
   joint limits, links ≥ 25 mm above the table, fingertip floor, workspace box.
4. **Probe:** the closed gripper lowers onto the bare kraft paper at table (-100, -15) mm at
   8 mm/s. Contact is detected when the real fingertip (FK of the encoders) starts lagging its
   command by more than 1.2 mm beyond free motion. The servos are soft (P=16), so contact
   shows up as a growing lag, not a stall. The contact height becomes table z = 0.
   Measured: -5.0, -3.8, -4.8, -4.8, -5.5 mm on five runs.
5. **Pick:**
   - Hover over the cheese with the gripper opened to 35 (of 100); it does not need to open
     fully.
   - Descend to 4 mm above the measured table.
   - Hold until the real fingertip is within 1.5 mm of that depth (the arm sags or lags several
     mm under load).
   - Close, then lift.
6. **Straight to the pizza:**
   - Move from the tray to 75 mm above the target.
   - Take a wrist frame, open and shake the wrist, close again.
   - Take a second wrist frame at the same pose and finger position.
   - The fingertip area changing between the two frames = cheese was held (the release
     check). Cheese that leaves gets darker; cheese that only shifts shows both directions.
   - If nothing was held, the arm goes back to the tray from there and tries once more, 6 mm
     deeper.
7. **Rest:** back to rest, then torque off.
8. **Label:** the overhead camera compares the target before and after (arm at rest both
   times). The area that turned bright white is the delivered cheese: `delivered_mm2`.

### Salami differences (`PROFILES` in pick_demo.py)

- **Reach:** the salami tray is 326 mm from the pan axis, so the gripper comes in tilted 22–25°.
  The pick is at most 12 mm from the centre of the slices toward the robot.
- **Grasp:** the grip opens to 30 and grasps 1 mm above the table, pressing onto the slices.
- **Lift check:** after closing, lift 20 mm and compare the wrist views. If the view did not
  change, the fingers hold the tray: set it down, let go, stop.
- **Place:** travel at 60 mm, lower to 35 mm and open, so the slice lands flat.
- **Label:** any colour change at the target ("change" measure). A tray that moved > 60 mm or is
  gone = failure; nudged 15–60 mm = at best partial.

## What MiniCPM-V is used for, and how well it did

The model never produces coordinates or moves the arm. It answers questions about images; the
code decides what to do. Every call is saved in the episode under `vlm/`: images, prompt,
answer and latency (0.8–2 s per call).

| Check | Used for | Observed |
|---|---|---|
| Scene gate (hand/object over the workspace, tray contents, plan) | stop before moving | correct on all runs; one single tray read was wrong ("empty"), fixed by the majority vote |
| Fingers holding cheese (wrist close-up, one image per question) | second opinion next to the pixel measure | right on empty fingers and on a visible clump; missed a single shred against the pizza (run 052802) |
| Cheese heap at the target (zoomed overhead patch) | second opinion on the label | right on a bare spot and on a pasted heap; answers "heap" both before and after once the target already has cheese |
| Asked to compare two images | not used | reported a change between two identical images |

The episode label and the retry decision therefore come from classical pixel measures. MiniCPM
is the safety gate and the second opinion. When the signals contradict each other, the
episode gets `needs_review: true`.

## Episodes

```
robot/trials/<YYYYmmdd-HHMMSS>_<kind>/
  meta.json            task, outcome + reason, phases, targets, registration, MiniCPM gate,
                       transfers (per attempt: depth reached, held, released), delivered_mm2,
                       detector before/after, settings, code checksum, relabel notes
  joints.jsonl         30 Hz: commanded (sent) and measured joints, planned target, planned and
                       measured fingertip in table mm
  events.jsonl         phases, contacts, checks, safety stops
  overhead/            5 Hz overhead frames + the detector's observation for each
  wrist/               10 Hz wrist-camera frames
  vlm/                 MiniCPM calls (calls.jsonl) and the images they saw
  target_before.jpg, target_after.jpg   the patches the label is computed from
robot/trials/index.jsonl                one line per episode
```

Outcomes:

| Outcome | Meaning |
|---|---|
| `success` | ≥ 100 mm² of new cheese at the target (one shred is about 160 mm²) |
| `partial_success` | 15–100 mm² |
| `failure` | the arm moved but delivered nothing, or a safety stop during motion |
| `precheck_stop` | stopped before the arm connected (camera moved, MiniCPM gate…); no motion data |
| `aborted` | stopped by the operator |
| `ok` | a `--mode hover-check` run (no pick) |

Episodes recorded before a rule existed were relabelled with the same measure; `meta.json`
keeps a `relabelled` note with the old label and why.

### To a LeRobot dataset

```bash
$PY robot/trials_to_lerobot.py --out robot/datasets/cheese_pick              # every pick where the arm moved
$PY robot/trials_to_lerobot.py --outcomes success partial_success --out ...   # only the good ones
```

One trial becomes one episode, resampled to 30 Hz:
- `observation.state`: measured joints (5 arm joints in degrees, gripper 0–100).
- `action`: the joints sent to the servos.
- `observation.images.top`: overhead camera, 640×360.
- `observation.images.wrist`: wrist camera, 640×480.
- `task`: the task string.

`meta/trial_outcomes.jsonl` maps each episode index to its trial, outcome and measurements, so
training can filter or weight episodes. Failures are kept on purpose.

Conversion takes about 100 s per minute of recording. The two cameras are encoded one after the
other, peaking at 1.4 GB; in parallel, AV1 encoding used over 6 GB and was killed by the OOM
killer. Loading back with `LeRobotDataset(repo_id, root=...)` was checked.

## Results so far (25 Oct 2026)

| Episode | Outcome | New cheese at target | Table found by probe | Notes |
|---|---|---|---|---|
| 021748 | failure | – | – | false contact in the probe (settling) |
| 022432 | ok | – | – | hover check: led to registration v2 |
| 051446 | precheck_stop | – | – | MiniCPM read the cheese tray as "empty" (fixed: majority vote) |
| 051528 | failure | 0 | – | false contact at the probe start (hold correction; fixed) |
| 051640 | failure | 0 | – | contact missed: soft servos lag instead of stalling (fixed) |
| 051831 | success | 160 mm² | -5.0 mm | grasp 12 mm above the table: a few shreds |
| 052033 | failure | 0 | -3.8 mm | false contact at 53–55 mm on the cheese descent (watch removed there) |
| 052309 | success | 210 mm² | -4.8 mm | grasp 4 mm, depth hold, gripper 35: a small clump |
| 052802 | partial_success | 70 mm² | -4.8 mm | first run straight from the tray to the pizza; one shred |
| 055116 | precheck_stop | – | – | false "camera moved": cross R next to the resting gripper (fixed) |
| 055119 | success | 208 mm² | -5.5 mm | release check missed shifted cheese, retried at -1 mm; both deliveries landed |

Since the last fixes (from 052309 on): 3 of 3 runs put cheese at the target, 2 of them above
the success threshold.

Release-check pairs with cheese held measured 1.4–4.9% change; "held" is ≥ 1%. There is no
empty pair at the drop pose yet, so the noise floor is unmeasured. The fractions are stored in
each episode to check this later.

## Calibration state behind the numbers

- **Robot registration** (`robot/registration.json`, v2):
  - The rest-pose estimate was corrected from a hover-check episode: the fingertips seen by
    the overhead camera at two hover points vs. FK of the measured joints, a 2D rigid fit,
    about 1 mm residual.
  - The yaw is uncertain to about ±5°, which means about 2 cm far from those points, for
    example at the pizza centre.
  - Height is measured by the probe on every run.
- **Camera:** on 25 Oct at 05:14 both tape crosses had moved (camera bumped). Only the camera
  rotation was refitted to the crosses (1.08°, 1 px residual). Focal length, distortion and
  scale were kept. A fresh bootstrap fit was rejected: it changed the fixed R–F distance by
  14 mm. Old files are in `config/history/`.
- **Camera-moved check:** at rest the gripper sits next to cross R. A cross under the arm no
  longer counts as evidence of a bump; F is the witness then.

## Known limits / next

- **Amount:** each grasp takes one shred or a small clump (160–210 mm² delivered). More would
  need a scooping motion or a second grasp per trip.
- **Soft servos:**
  - The arm sags about 4 mm when a hold ends and lags about 4° lifting against gravity.
  - The hold correction (integral) removes the steady error while holding still (the pan once
    stopped 7° short), and is released before every move.
  - Position lag is not a reliable contact sensor during big moves, so it is only used for the
    slow probe.
- **Calibration:** still provisional (about ±11 mm absolute); the measured calibration in the
  README would tighten the targets.
