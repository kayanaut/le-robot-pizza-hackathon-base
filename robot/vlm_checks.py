"""MiniCPM-V checks for the pick demo (Nebius Token Factory, via pizza_vision.reasoner).

The model never steers the arm: it answers yes/no questions about camera frames, and the
controller decides. Every call (images, prompt, answer, latency) is saved with the episode.

* gate(): before any motion, the live view's /reason (MiniCPM scene + tray check + plan):
  nothing over the workspace, the tray really holds the ingredient, the plan is valid. One
  call when the model agrees with the detector; a majority of 3 only when it does not.
* release(): wrist frames above the pizza, gripper closed, before and after the release (same
  pose, same finger position) -> was cheese held? Decided by a pixel measure (the fingertip
  area changed); MiniCPM is a second opinion, recorded for review.
* drop(): zoomed overhead patch at the drop target, before and after -> cheese heap there?
  (Weak once the target already has cheese: it answers "heap" both times.)

The episode label itself is classical: new_cheese_mm2() (shreds: pixels that turned bright
and white) or changed_mm2() (a slice: any clear colour change) between the overhead patches at
the target before and after (arm at rest both times).

Bench tests on recorded frames (2026-10-25): asked to compare two images, MiniCPM-V 4.5
reported a change between two identical images, so every question is about one image and the
comparison is done in code. It got the zoomed pizza patch right (no heap / pasted heap) and
the empty fingers right, but missed cheese pasted onto the fingers.
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pizza_vision import config  # noqa: E402
from pizza_vision.reasoner import Reasoner, ReasonerError, _image  # noqa: E402

VISION = "http://127.0.0.1:8765"

# One image per question, never "compare these": asked to compare, the model reports a
# change even between two identical images. The comparison is done in code.
FINGERS_PROMPT = """Close-up from a camera mounted on a robot gripper. The two rounded
light-blue shapes at the bottom are the gripper's fingers; behind them is the work surface
(a pizza, brown paper or a tray). Look only at the fingers and the space between and just
beyond their tips. Is any {what} stuck to, held between or hanging from the fingers?
Answer JSON only:
{{"held": true|false, "amount": "none"|"a little"|"some"|"a lot",
 "notes": "<what is at the finger tips>"}}"""
WHAT = {"cheese": "white shredded cheese (strands or shreds)", "salami": "salami (a red slice, maybe folded)",
        "mushrooms": "mushroom slices", "cucumber": "cucumber slices"}

SPOT_PROMPT = """Overhead photo of a small patch of a pizza (zoomed in). Is there a heap of
white or pale-yellow shredded cheese (many thin strands piled together) in this patch? A few
tiny pale specks or burnt spots do not count. Answer JSON only:
{"cheese_heap": true|false, "notes": "<short>"}"""

FINGER_ROI = (150, 230, 510, 480)        # x0, y0, x1, y1 of the 640x480 wrist frame
HOLD_FRACTION = 0.01                     # brighter share of FINGER_ROI that counts as holding


def finger_crop(img: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = FINGER_ROI
    return img[y0:y1, x0:x1]


def changed_fraction(a: np.ndarray, b: np.ndarray, thresh: int = 40) -> float:
    """Share of pixels that got clearly brighter (white cheese on brown/blue), a and b same pose."""
    ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(int)
    gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(int)
    return float(np.mean((gb - ga) > thresh))


class VLM:
    def __init__(self, log_dir: Path | None):
        cfg = config.load()
        self.rc = cfg.reasoner
        self.r = Reasoner(cfg.reasoner, cfg.scene.ingredients)   # raises ReasonerError: no key
        self.log_dir = log_dir
        self.n = 0
        if log_dir is not None:
            (log_dir / "vlm").mkdir(parents=True, exist_ok=True)

    def _save(self, name: str, images: list[np.ndarray], record: dict) -> dict:
        self.n += 1
        if self.log_dir is not None:
            stem = f"{self.n:02d}_{name}"
            for i, im in enumerate(images):
                cv2.imwrite(str(self.log_dir / "vlm" / f"{stem}_img{i + 1}.jpg"), im)
            with (self.log_dir / "vlm" / "calls.jsonl").open("a") as f:
                f.write(json.dumps({"n": self.n, "check": name, "t": round(time.time(), 3),
                                    "images": [f"{stem}_img{i + 1}.jpg" for i in range(len(images))],
                                    **record}, default=float) + "\n")
        return record

    def _ask(self, name: str, images: list[np.ndarray], prompt: str) -> dict:
        content = [_image(im, self.rc.image_width) for im in images]
        content.append({"type": "text", "text": prompt})
        try:
            res = self.r._ask(content)
            rec = {"ok": res["answer"] is not None, "answer": res["answer"], "text": res["text"][:1000],
                   "ms": res["ms"], "model": res["model"], "prompt": prompt}
        except ReasonerError as e:
            rec = {"ok": False, "answer": None, "error": str(e), "prompt": prompt}
        rec = self._save(name, images, rec)
        rec["n"] = self.n
        return rec

    def _gate_once(self, instruction: str, ingredient: str) -> dict:
        q = urllib.parse.quote(instruction)
        try:
            req = urllib.request.Request(f"{VISION}/reason?q={q}", method="POST")
            with urllib.request.urlopen(req, timeout=self.rc.timeout_s + 10) as r:
                res = json.loads(r.read())
        except OSError as e:
            return self._save("gate", [], {"ok": False, "error": str(e)})
        chk, act = res.get("check") or {}, res.get("next_action") or {}
        tray = next((t for t in chk.get("trays", []) if t["ingredient"] == ingredient), None)
        return self._save("gate", [], {
            "ok": bool(res.get("ok")), "over_workspace": chk.get("over_workspace"), "what": chk.get("what"),
            "tray_says": tray and tray["model_says"], "plan": [act.get("ingredient"), act.get("target")],
            "reasoning": res})

    def gate(self, instruction: str, ingredient: str, votes: int = 3) -> dict:
        """Scene check + plan through the live view (same frame the detector used).

        Something over the workspace in any answer stops the run. The tray answer is noisy (the
        cheese tray once read "empty" 20 s after "cheese"): one call when it agrees with the
        detector, otherwise a majority of `votes` calls.
        """
        answers, problems = [], []
        for _ in range(votes):
            g = self._gate_once(instruction, ingredient)
            answers.append({k: g.get(k) for k in ("over_workspace", "what", "tray_says", "plan", "error")})
            if g.get("over_workspace"):
                problems.append(f"over the workspace: {g.get('what')}")
                break
            yes = sum(1 for x in answers if x["tray_says"] == ingredient)
            if (len(answers) == 1 and yes == 1) or yes * 2 > votes or (len(answers) - yes) * 2 > votes:
                break
        if not problems:
            if all(x["over_workspace"] is None for x in answers):
                problems.append("scene check failed: " + str(answers[-1].get("error")))
            yes = sum(1 for x in answers if x["tray_says"] == ingredient)
            if yes * 2 <= len(answers):
                problems.append(f"{ingredient} tray read as {[x['tray_says'] for x in answers]}")
        return {"pass": not problems, "problems": problems, "answers": answers}

    def release(self, held: np.ndarray, after: np.ndarray, ingredient: str = "cheese") -> dict:
        """release_change() plus MiniCPM's opinion on the before-release frame (one call)."""
        out = release_change(held, after)
        r = self._ask("fingers_before_release", [finger_crop(held)],
                      FINGERS_PROMPT.format(what=WHAT.get(ingredient, ingredient)))
        said = (r.get("answer") or {}).get("held") if r["ok"] else None
        out.update(held=out["held"] or said is True, model_held=said,
                   amount=(r.get("answer") or {}).get("amount"), calls=[r["n"]])
        return out

    def spot(self, name: str, patch: np.ndarray) -> bool | None:
        big = cv2.resize(patch, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        r = self._ask(name, [big], SPOT_PROMPT)
        v = (r.get("answer") or {}).get("cheese_heap") if r["ok"] else None
        return v if isinstance(v, bool) else None

    def drop(self, before: np.ndarray, after: np.ndarray) -> dict:
        """Patches around the drop target (same pixels) before and after."""
        hb, ha = self.spot("drop_before", before), self.spot("drop_after", after)
        return {"cheese_added": None if hb is None or ha is None else (ha and not hb),
                "heap_before": hb, "heap_after": ha}


def overhead() -> tuple[dict, np.ndarray]:
    """Latest overhead frame and the observation made on it."""
    with urllib.request.urlopen(VISION + "/raw_with_observation", timeout=3) as r:
        body = r.read()
    k = int.from_bytes(body[:8], "big")
    img = cv2.imdecode(np.frombuffer(body[8 + k:], np.uint8), cv2.IMREAD_COLOR)
    return json.loads(body[8:8 + k]), img


def target_patch(img: np.ndarray, px, half=(70, 55)) -> np.ndarray:
    u, v = int(px[0]), int(px[1])
    return img[max(0, v - half[1]):v + half[1], max(0, u - half[0]):u + half[0]].copy()


def tray_mask(observations, shape, px, half=(70, 55), grow_px: int = 15) -> np.ndarray:
    """Tray areas (in any of the observations, e.g. before and after) inside the target patch:
    a pushed tray reaching into the patch is not a placed topping (run 111317)."""
    m = np.zeros(shape[:2], np.uint8)
    for o in observations:
        for t in o.get("trays", []):
            if t.get("polygon_px"):
                cv2.fillPoly(m, [np.asarray(t["polygon_px"], np.int32)], 1)
    m = cv2.dilate(m, np.ones((2 * grow_px + 1, 2 * grow_px + 1), np.uint8))
    return target_patch(m, px, half).astype(bool)


def white_mask(before: np.ndarray, after: np.ndarray, exclude=None) -> np.ndarray:
    """Pixels that turned bright and white (shredded cheese on red sauce) between two overhead
    patches of the same pixels (native resolution: no morphological opening, a shred is only
    1-2 px wide)."""
    gb = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(int)
    ga = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(int)
    hsv = cv2.cvtColor(after, cv2.COLOR_BGR2HSV)
    m = ((ga - gb) > 35) & (hsv[..., 1] < 90) & (hsv[..., 2] > 150)
    return m & ~exclude if exclude is not None else m


def new_cheese_mm2(before: np.ndarray, after: np.ndarray, mm_per_px, exclude=None) -> float:
    """Area of white_mask(). Bench: empty run 0 mm2, still frames 0, one shred ~160, a small
    clump ~210 (runs 20261025-052033, -051831, -052309)."""
    m = white_mask(before, after, exclude)
    return round(float(m.sum()) * float(mm_per_px[0]) * float(mm_per_px[1]), 1)


def release_change(held: np.ndarray, after: np.ndarray) -> dict:
    """Wrist frames at the drop pose, gripper closed, before and after opening + shaking:
    held = the fingertip area changed (either way: an item that left gets darker, one that
    only shifted shows both). Needs no model, so it also runs with MiniCPM off.
    Held: cheese 1.4-4.9%, salami 5-34%; empty fingers 0.0% (run 061348)."""
    a, b = finger_crop(held), finger_crop(after)
    ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(int)
    gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(int)
    d = gb - ga
    change = float(np.mean(np.abs(d) > 40))
    return {"held": change >= HOLD_FRACTION, "change_fraction": round(change, 4),
            "darker_fraction": round(float(np.mean(d < -40)), 4),
            "brighter_fraction": round(float(np.mean(d > 40)), 4), "pixels_say": change >= HOLD_FRACTION}


def wrist_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of two wrist frames above the fingers (downscaled grey). Lifting 20 mm makes
    the table recede (0.65-0.78 on cheese picks); a lifted container stays put (0.935)."""
    def g(im):
        x = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (160, 120)).astype(float)[:85]
        return x - x.mean()
    x, y = g(a), g(b)
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def change_mask(before: np.ndarray, after: np.ndarray, exclude=None) -> np.ndarray:
    """Pixels whose colour clearly changed (Lab distance > 25) between two overhead patches of
    the same pixels: a salami slice is darker and redder than the sauce."""
    la = cv2.cvtColor(cv2.GaussianBlur(before, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(float)
    lb = cv2.cvtColor(cv2.GaussianBlur(after, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(float)
    m = np.linalg.norm(lb - la, axis=2) > 25
    if exclude is not None:
        m &= ~exclude
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)


def changed_mm2(before: np.ndarray, after: np.ndarray, mm_per_px, exclude=None) -> float:
    """Area of change_mask() (a slice is large: small specks are opened away)."""
    m = change_mask(before, after, exclude)
    return round(float(m.sum()) * float(mm_per_px[0]) * float(mm_per_px[1]), 1)


def _camera():
    from pizza_vision.geometry import CameraModel     # not .calibration: it needs scipy
    return CameraModel.from_dict(json.loads(config.load().calibration_file.read_text())["camera"])


def table_to_px(p_table_mm) -> np.ndarray:
    return _camera().project(np.array([p_table_mm], float))[0]


def px_to_table(px, z: float = 0.0) -> np.ndarray:
    return _camera().backproject(np.asarray(px, float).reshape(-1, 2), z)[:, :2]


def plain_surface(img: np.ndarray, obs: dict, p_table_mm, patch_mm: float = 12.0, clear_mm: float = 25.0,
                  avoid_pizza: bool = True, tray_clear_mm: float = 60.0, max_spread: float = 25.0) -> tuple[bool, str]:
    """Is this table point a free, plain spot for the touch-down probe? At least tray_clear_mm
    from every tray outline (the outline covers the contents; the flared paper walls reach
    20-40 mm further and look like the kraft: probes 30 mm out touched rims at 22-34 mm), and
    clear_mm from detected pieces and (unless avoid_pizza is off) the pizza, and a plain patch
    in the overhead image (no stray slice, shred or edge)."""
    cam = _camera()
    u, v = cam.project(np.array([[p_table_mm[0], p_table_mm[1], 0.0]]))[0]
    if not (40 <= u < img.shape[1] - 40 and 40 <= v < img.shape[0] - 40):
        return False, "outside the image"
    mmpp = cam.mm_per_px(np.array([[u, v]]), 0.0)[0]
    clear_px = clear_mm / float(mmpp.mean())
    tray_px = tray_clear_mm / float(mmpp.mean())
    for t in obs["trays"]:
        if t.get("polygon_px"):
            d = cv2.pointPolygonTest(np.asarray(t["polygon_px"], np.float32), (float(u), float(v)), True)
            if d > -tray_px:
                return False, f"within {tray_clear_mm:.0f} mm of the {t['ingredient']} tray"
    for pc in obs.get("pieces", []):
        dist_mm = float(np.linalg.norm(np.asarray(pc["centre"]["px"]) - [u, v]) * mmpp.mean())
        if dist_mm < clear_mm + (pc.get("diameter_mm") or 30.0) / 2:
            return False, f"near a {pc['ingredient']} piece"
    pz = obs["pizza"]
    if avoid_pizza and pz["status"] in ("ok", "held") and pz.get("outline_px"):
        d = cv2.pointPolygonTest(np.asarray(pz["outline_px"], np.float32), (float(u), float(v)), True)
        if d > -clear_px:
            return False, "on or near the pizza"
    hx, hy = int(patch_mm / mmpp[0]), int(patch_mm / mmpp[1])
    patch = img[int(v) - hy:int(v) + hy + 1, int(u) - hx:int(u) + hx + 1]
    lab = cv2.cvtColor(cv2.GaussianBlur(patch, (3, 3), 0), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    spread = float(np.percentile(np.linalg.norm(lab - np.median(lab, axis=0), axis=1), 95))
    if spread > max_spread:
        return False, f"not a plain surface (colour spread {spread:.0f})"
    return True, f"plain (colour spread {spread:.0f})"


def mm_per_px_at(px, z: float = 15.0) -> np.ndarray:
    return _camera().mm_per_px(np.array([px], float), z)[0]


def latest_wrist(trial_dir: Path, after_t: float, timeout: float = 2.0) -> np.ndarray | None:
    """Newest wrist frame the recorder saved after `after_t` (the recorder owns the camera)."""
    end = time.time() + timeout
    while time.time() < end:
        lines = (trial_dir / "wrist" / "frames.jsonl").read_text().splitlines()
        if lines:
            last = json.loads(lines[-1])
            if last["t"] >= after_t:
                return cv2.imread(str(trial_dir / "wrist" / last["file"]))     # None if unreadable
        time.sleep(0.1)
    return None
