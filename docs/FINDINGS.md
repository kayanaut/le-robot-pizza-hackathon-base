# Pick-and-place findings: what works, what fails, and why

Findings from the supervised SO-101 picks on 25 Oct 2026: shredded cheese and salami slices,
from the trays onto the pizza targets. Every run is an episode in `robot/trials/` (see
[ROBOT.md](ROBOT.md)). The table of all episodes is generated:
[robot/trials/SUMMARY.md](../robot/trials/SUMMARY.md) (`python3 robot/summarize_trials.py`).

Episode ids below are the timestamps in `robot/trials/<id>_<kind>/`.

## In short

* **Cheese works.** With the current recipe, 4 of 4 runs put cheese on the centre target:
  - 3 successes (160–210 mm² new cheese);
  - 1 partial (one shred, 70 mm²).

  Each grasp takes only one shred or a small clump.
* **Salami: picking works, releasing does not yet.** Of 4 runs since the fixes:
  - 4 of 4 held a slice;
  - 2 slices reached the pizza: 1 clean success (left target), 1 placed but the tray was pushed
    (top target, partial);
  - 2 slices stuck to the outside of a finger and never released (right and bottom targets,
    failures).

  The first salami run lifted the whole tray and is the reason for the lift check.
* **Labels come from the overhead camera.** The label is the area that changed at the target
  between the frames before and after the run, with the arm at rest both times, and the tray
  must not have moved. MiniCPM-V and the detector are recorded as second opinions. Several early
  labels were wrong and were relabelled by eye; each `meta.json` keeps the old label and why.

## What succeeds, and the recipe that does it

**Common to both ingredients:**
- **Table height:** touch the bare kraft first. The real table is found 3.8–6.0 mm below the
  model on every run. All heights are then relative to that touch.
- **Depth hold:** before closing, hold until the real fingertip (forward kinematics of the
  encoders, not the command) is within 1.5 mm of the grasp depth. It reached 0.0–4.8 mm for
  targets of 1 and 4 mm.
- **Direct path:** go straight from the tray to above the target. Check the release with the
  wrist camera at that pose. Retry once if nothing was held.

**Cheese** (episodes 052309, 052802, 055119):
- grip opens to 35 (partly);
- grasp 4 mm above the probed table;
- release from 75 mm with wrist shakes.

12 mm above the table took only a few strands (051831).

**Salami** (episode 061057, clean success):
- pick near the centre of the slices in the tray, at most 12 mm toward the robot;
- grip opens to 30;
- grasp 1 mm above the table (pressing onto the slices);
- travel at 60 mm, then lower to 35 mm and open, so the slice lands flat;
- the lift check after 20 mm confirms the tray stayed put.

The tray is 326 mm from the arm's pan axis, near the reach limit, so the gripper comes in tilted
22–25°.

## Failure modes found

| # | What happened | Cause | Episodes | Fix | Status |
|---|---|---|---|---|---|
| 1 | Probe "touched" the table 48–60 mm too high | contact test running while the arm still settled; then the hold correction made the elbow stick when the motion reversed | 021748, 051528 | settle before probing; release the hold correction before every move; watch only after 8 mm of travel | fixed |
| 2 | Probe pushed 15 mm "into" the table without detecting it | soft servos (P=16) do not stall on contact, their lag grows instead | 051640 | contact = lag 1.2 mm above free motion for 4 samples | fixed (5 probes since) |
| 3 | "Contact" at 53–55 mm on the cheese descent | releasing the hold lets the arm sag 4 mm, and the recovery looks like contact | 052033 | no contact test on tray descents; the probe already measured the table | fixed |
| 4 | Registration off by ~35 mm | first estimate from one rest-pose fingertip observation | 022432 (hover check) | 2D fit from the fingertips seen at two hover points | fixed (±5° yaw left) |
| 5 | A joint stopped 7° short of its goal | friction + low servo gain | 022432 | integral correction while holding still | fixed |
| 6 | Camera bumped (twice), targets ~1 cm off | people at the table | before 051446, after 060429 | `tools/reaim_camera.py` refits the camera rotation only | tool ready; re-run after any bump |
| 7 | Run refused: "camera moved" | resting gripper next to cross R confused its detection | 055116 | crosses under the arm are ignored for the bump check | fixed |
| 8 | Run refused: MiniCPM read the cheese tray as "empty" | single noisy answer | 051446 | majority vote, only when the model disagrees with the detector | fixed |
| 9 | Wrong labels: delivered cheese counted as failure | detector's cheese area insensitive to a few shreds; MiniCPM saw "heap" before and after | 051831, 052309 | overhead before/after measure | fixed, relabelled |
| 10 | **Salami: lifted the whole tray**, carried it onto the pizza; an operator took it off by hand while the arm moved | pick 30 mm toward the robot + grip 45 put a finger on the tray wall; the pinch held paper + slices | 060429 | lift 20 mm and compare wrist views (tray lifted 0.94 vs normal 0.46–0.78 → put it down, stop); tray-moved rule in the label; grip 30, pick near the centre | fixed; not yet triggered since |
| 11 | Salami: deeper retry pushed the tray 26 mm | retry goes 3 mm deeper (-2 mm), into the tray bottom | 061348 | label: nudged tray turns success into partial | open: the retry should shift sideways, not go deeper |
| 12 | Salami: slice stuck on a finger, not released | salami is sticky; opening + wrist shakes are not enough | 061607, 061736 | — | open: touch the slice down on the pizza before opening, or a short wipe |
| 13 | Each cheese grasp takes 1–2 shreds | the pinch at the fingertips is small | all cheese | — | open: scooping motion or two grasps per trip |
| 14 | MiniCPM unreliable on details | asked to compare two images, it reported a change between identical images; missed single shreds on the fingers | bench tests, 052802, 055119 | used only as the pre-motion gate and a recorded second opinion | by design |

## Checks and how well they did

- **Release check** (wrist camera at the drop pose, fingers closed, before vs after opening):
  - held cheese: 1.4–4.9% change;
  - held salami: 5–34%;
  - empty fingers: 0.0% (061348, first attempt).

  "Held" is ≥ 1%. It was right whenever reviewed. In 061607 it correctly said "held", but the
  slice stayed on the finger, so held does not mean released.
- **Lift check** (wrist views at grasp depth vs +20 mm): normal 0.46–0.78, tray lifted 0.935.
  The 0.88 threshold rests on one lifted example.
- **MiniCPM gate:** correct on every run once the majority vote was added. It runs once per
  run, with re-asks only when it disagrees with the detector.
- **Overhead label:**
  - cheese ("white" measure): nothing 0 mm², a shred ~160, a small clump ~210;
  - salami ("change" measure): slices 3000–8000 mm².

  It also reacts to anything else that changes at the target (a tray, a hand). That is what the
  tray-moved rule and review are for.

## Safety notes

- During 060429 a hand entered the workspace while the arm moved. Nothing detects hands once
  the arm is moving (MiniCPM checks only before motion), so the operator remains the safety
  system. A continuous hand check would be the next safety step: for example, the detector's
  "something over the workspace" at a low frame rate, stopping the arm.
- Torque is switched off only at rest. Every stop retreats straight up, then goes to rest; this
  worked on all runs.

## Resource notes

- **Vision server at 3 fps** (was 10): enough for targets, the gate and episode frames.
- **IK along lines:** warm-started from the previous point. The full search had taken 30 s per
  line when the tray needed a tilted gripper.
- **Dataset export:** encodes the cameras one after the other, peaking at 1.4 GB. In parallel it
  took over 6 GB and was killed by the OOM killer.
- **MiniCPM calls per run:**
  - gate: 1, or 3 when it disagrees with the detector;
  - release check: 1 per attempt;
  - target-spot calls: dropped (weak).

## Next

1. **Salami release** (the main open problem, 2 of 4 runs): lower the slice onto the pizza
   (touch down) before opening, then slide the fingers out sideways.
2. **Salami retry:** shift 15 mm within the slices instead of going deeper.
3. **Cheese amount:** try a short scooping motion before closing.
4. **Hand monitoring during motion.**
5. **Measured camera calibration** (README): ±11 mm → ~±3 mm.
