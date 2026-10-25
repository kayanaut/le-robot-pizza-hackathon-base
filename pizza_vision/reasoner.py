"""Scene reasoner: a vision-language model (Nebius Token Factory) on top of the detector.

Three model calls per frame, run in parallel. The first two are an independent check that
never sees the detector's answers (nothing to echo); their answers are compared with the
detector in code:

* trays: one close-up per detected tray -> what it holds (closed answer set).
* scene: a crop of the work area (pizza + trays) -> hand, person or object over it; the whole
  frame -> person at the table, which ingredients sit in trays (catches missed trays).
* plan: the camera frame and annotated view plus the detector's summary and an optional
  operator instruction -> the next topping (ingredient -> target).

The suggested action is checked against the observation and the check, and its pick/place
points come from the detector: the model never produces coordinates. Toppings lying on the
pizza are left to the detector (the model misses and invents them on these frames).
Nothing here talks to the robot.
"""

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .config import ReasonerConfig

SCHEMA = "pizza_vision.reasoning/v1"

TRAYS_PROMPT = """These {n} images are close-ups of paper trays at a pizza station, in order.
For each one, choose what it holds, exactly one of: {choices}.
Answer JSON only, one entry per image: {{"trays": ["...", ...]}}"""

SCENE_PROMPT = """Two overhead images of a robot pizza station. Image 1: the work area (pizza,
ingredient trays, brown paper). Image 2: the whole station. The blue robot arm is part of the
station and never counts as a person or object.
1. In image 1, is a human hand, arm or person, or a foreign object (tool, cup, phone, cloth),
   over the pizza, the trays or the paper?
2. In image 2, is a person or a hand anywhere at or on the white table?
3. In image 2, which of these are in paper trays: {ingredients}?
Answer JSON only:
{{"over_workspace": true|false, "person_at_table": true|false,
"what": "<what you saw for 1 and 2, or empty>", "trays_seen": ["...", ...]}}"""

PLAN_PROMPT = """You plan the next step of a robot pizza-topping station seen by a fixed
overhead camera. An SO-101 robot arm (top of the image) puts toppings from four paper trays
onto a pizza on brown kraft paper. Ingredients: {ingredients}. Five placement targets on the
pizza: centre (C), top (T, toward the robot), bottom (B, toward the camera), left (L),
right (R). {images}
A detector measured the scene; its summary is given as JSON and is authoritative for what
lies where. Choose the next topping to place: one tray the detector reports as ok and one
target it reports as free. Follow the operator's instruction if there is one; otherwise
spread different ingredients over the free targets. Use the names exactly as listed.
Answer with ONE JSON object and nothing else:
{{"scene_summary": "<one sentence>",
 "next_action": {{"ingredient": "<name>", "target": "<target name>"}} or null,
 "reason": "<why this action, or why none>"}}"""

IMAGE_TEXT = {
    "raw": "the camera frame as captured",
    "overlay": "the detector's annotated view (pizza outline, target letters, tray labels)",
}

# the overlay's letters and the US spelling
TARGET_ALIASES = {
    "c": "centre",
    "center": "centre",
    "t": "top",
    "b": "bottom",
    "l": "left",
    "r": "right",
}


class ReasonerError(RuntimeError):
    pass


def load_key(rc: ReasonerConfig) -> str:
    """API key from the environment, else the "API KEY:" line of the key file. Never logged."""
    key = os.environ.get(rc.key_env, "").strip()
    if key:
        return key
    try:
        for line in rc.key_file.read_text().splitlines():
            name, _, value = line.partition(":")
            if name.strip().lower() in ("api key", "api_key", "key") and value.strip():
                return value.strip()
    except OSError:
        pass
    raise ReasonerError(f"no API key: set {rc.key_env} or add an 'API KEY:' line to {rc.key_file}")


def _mm(p) -> list | None:
    return [round(v) for v in p["table_mm"][:2]] if p and p.get("table_mm") else None


def summarize(obs: dict) -> dict:
    """The parts of an observation the planner needs, without outlines and covariances."""
    pz = obs["pizza"]
    return {
        "pizza": {
            "status": pz["status"],
            "centre_mm": _mm(pz.get("centre")),
            "diameter_mm": pz.get("diameter_mm"),
        },
        "targets": [
            {
                "name": t["name"],
                "state": "missing"
                if not t["valid"]
                else "under_arm"
                if t["occluded_by_arm"]
                else ("occupied by " + str(t["occupied_by"]) if t["occupied_by"] else "free"),
            }
            for t in obs["targets"]
        ],
        "trays": [{"ingredient": t["ingredient"], "status": t["status"]} for t in obs["trays"]],
        "pieces": [
            {
                "ingredient": p["ingredient"],
                "location": p["location"],
                "nearest_target": p.get("nearest_target"),
            }
            for p in obs.get("pieces", [])
        ],
        "arm_in_workspace": obs["arm"]["visible_in_workspace"],
        "lighting": obs["lighting"]["status"],
        "missing": obs["missing"],
        "warnings": obs["warnings"],
    }


def _data_url(img: np.ndarray, width: int) -> str:
    if img.shape[1] > width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), cv2.INTER_AREA)
    jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode()


def _image(img: np.ndarray, width: int) -> dict:
    return {"type": "image_url", "image_url": {"url": _data_url(img, width)}}


def _parse(text: str) -> dict:
    """The model's JSON object; tolerates <think> blocks and ``` fences around it."""
    text = text.rsplit("</think>", 1)[-1]
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in the answer")
    return json.loads(m.group(0))


def _name(v, aliases: dict | None = None) -> str | None:
    if not isinstance(v, str):
        return None
    v = v.strip().lower()
    return (aliases or {}).get(v, v)


def _bbox(points: np.ndarray, pad: int, shape) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    x0, y0 = np.maximum(points.min(0) - pad, 0).astype(int)
    x1, y1 = np.minimum(points.max(0) + pad, (w, h)).astype(int)
    return x0, y0, x1, y1


def tray_crops(frame: np.ndarray, obs: dict, pad: int = 12) -> list[tuple[str, np.ndarray]]:
    """(detector label, 2x close-up) for every tray with an outline."""
    out = []
    for t in obs["trays"]:
        if not t.get("polygon_px"):
            continue
        x0, y0, x1, y1 = _bbox(np.asarray(t["polygon_px"]), pad, frame.shape)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        crop = cv2.resize(frame[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        out.append((t["ingredient"], crop))
    return out


def workspace_crop(frame: np.ndarray, obs: dict, pad: int = 40) -> np.ndarray:
    """The pizza and the trays the detector found, with a margin; the whole frame if none."""
    pts = [np.asarray(t["polygon_px"]) for t in obs["trays"] if t.get("polygon_px")]
    if obs["pizza"].get("outline_px"):
        pts.append(np.asarray(obs["pizza"]["outline_px"]))
    if not pts:
        return frame
    x0, y0, x1, y1 = _bbox(np.vstack(pts), pad, frame.shape)
    return frame[y0:y1, x0:x1]


def _names(v) -> list[str]:
    return [_name(x) for x in v if isinstance(x, str)] if isinstance(v, list) else []


def compare_check(trays: dict | None, labels: list[str], scene: dict | None, obs: dict) -> dict:
    """The check calls' answers against the detector (None where a call failed)."""
    out = {}
    if trays is not None:
        said = _names(trays.get("trays"))
        said += [None] * (len(labels) - len(said))
        out["trays"] = [
            {"ingredient": lab, "model_says": s, "agree": s == lab} for lab, s in zip(labels, said)
        ]
        out["trays_agree"] = all(t["agree"] for t in out["trays"])
    if scene is not None:
        seen = set(_names(scene.get("trays_seen")))
        out.update(
            over_workspace=bool(scene.get("over_workspace")),
            person_at_table=bool(scene.get("person_at_table")),
            what=scene.get("what") or None,
            trays_seen=sorted(seen),
            # trays the detector lost but the model sees: a hint, they still have no pick point
            detector_missed=[
                t["ingredient"]
                for t in obs["trays"]
                if t["status"] == "missing" and t["ingredient"] in seen
            ],
        )
    return out


def ground(plan: dict, obs: dict, check: dict) -> dict:
    """Check the suggested next action against the observation and the scene check; add the
    detector's pick and place points."""
    act = plan.get("next_action")
    if not isinstance(act, dict):
        return {"valid": False, "reason": "model suggested no action"}
    ing, tname = _name(act.get("ingredient")), _name(act.get("target"), TARGET_ALIASES)
    tray = next((t for t in obs["trays"] if t["ingredient"] == ing), None)
    tgt = next((t for t in obs["targets"] if t["name"] == tname), None)
    problems = []
    if tray is None:
        problems.append(f"unknown ingredient {act.get('ingredient')!r}")
    elif tray["status"] != "ok" or not tray["pick_point"]:
        problems.append(f"tray {tray['ingredient']} is {tray['status']}")
    if tgt is None:
        problems.append(f"unknown target {act.get('target')!r}")
    elif not tgt["valid"] or tgt["occluded_by_arm"] or tgt["occupied_by"]:
        problems.append(f"target {tgt['name']} is not free")
    if obs["arm"]["visible_in_workspace"]:
        problems.append("arm is in the workspace")
    if "over_workspace" not in check:
        problems.append("scene check failed")
    elif check["over_workspace"]:
        problems.append(f"something over the workspace: {check['what']}")
    if "trays" not in check:
        problems.append("tray check failed")
    for t in check.get("trays", []):
        if t["ingredient"] == ing and not t["agree"]:
            problems.append(f"check sees {t['model_says']} in the {ing} tray")
    out = {
        "valid": not problems,
        "reason": "; ".join(problems) or None,
        "ingredient": ing,
        "target": tname,
    }
    if tray is not None and tray["pick_point"]:
        out["pick_point"] = {k: tray["pick_point"][k] for k in ("px", "table_mm", "sigma_mm")}
    if tgt is not None and tgt["valid"]:
        out["place_point"] = {k: tgt[k] for k in ("px", "table_mm", "sigma_mm")}
    return out


class Reasoner:
    def __init__(self, rc: ReasonerConfig, ingredients: tuple[str, ...]):
        self.rc, self.ingredients = rc, ingredients
        self.key = load_key(rc)
        self.pool = ThreadPoolExecutor(3)

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(
            self.rc.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.rc.timeout_s) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            raise ReasonerError(f"{self.rc.model}: HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise ReasonerError(f"{self.rc.base_url}: {e}") from None

    def _ask(self, content: list, system: str | None = None, temperature: float = 0.0) -> dict:
        """One chat call -> {"answer": parsed JSON | None, "text", "usage", "model", "ms"}."""
        msgs = [{"role": "system", "content": system}] if system else []
        msgs.append({"role": "user", "content": content})
        t0 = time.time()
        resp = self._post(
            {
                "model": self.rc.model,
                "temperature": temperature,
                "max_tokens": self.rc.max_tokens,
                "messages": msgs,
            }
        )
        text = resp["choices"][0]["message"].get("content") or ""
        try:
            answer = _parse(text)
        except ValueError:  # json.JSONDecodeError is a ValueError
            answer = None
        return {
            "answer": answer,
            "text": text,
            "usage": resp.get("usage"),
            "model": resp.get("model", self.rc.model),
            "ms": round((time.time() - t0) * 1000),
        }

    def _trays(self, obs: dict, raw: np.ndarray) -> tuple[dict | None, list[str]]:
        crops = tray_crops(raw, obs)
        if not crops:
            return None, []
        choices = ", ".join(self.ingredients) + ", empty, other"
        content = [_image(c, self.rc.image_width) for _, c in crops]
        content.append({"type": "text", "text": TRAYS_PROMPT.format(n=len(crops), choices=choices)})
        return self._ask(content), [lab for lab, _ in crops]

    def _scene(self, obs: dict, raw: np.ndarray) -> dict:
        content = [
            _image(workspace_crop(raw, obs), self.rc.image_width),
            _image(raw, self.rc.image_width),
            {"type": "text", "text": SCENE_PROMPT.format(ingredients=", ".join(self.ingredients))},
        ]
        return self._ask(content)

    def _plan(self, obs: dict, imgs: dict, instruction: str | None) -> dict:
        use = [k for k in self.rc.images if imgs.get(k) is not None]
        described = "; ".join(f"image {i + 1}: {IMAGE_TEXT[k]}" for i, k in enumerate(use))
        system = PLAN_PROMPT.format(
            ingredients=", ".join(self.ingredients), images=f"You get {described}."
        )
        if instruction:
            system += '\nAlso add "answer": "<reply to the operator>" to the object.'
        content = [_image(imgs[k], self.rc.image_width) for k in use]
        text = "Detector summary:\n" + json.dumps(summarize(obs))
        if instruction:
            text += "\nOperator: " + instruction
        content.append({"type": "text", "text": text})
        return self._ask(content, system, self.rc.temperature)

    def reason(
        self,
        obs: dict,
        raw: np.ndarray,
        overlay: np.ndarray | None = None,
        instruction: str | None = None,
    ) -> dict:
        """Scene check + plan on one frame. `instruction` is free text from the operator
        (a goal such as "salami on every side", or a question; answered in plan.answer)."""
        t0 = time.time()
        futures = {
            "trays": self.pool.submit(self._trays, obs, raw),
            "scene": self.pool.submit(self._scene, obs, raw),
            "plan": self.pool.submit(
                self._plan, obs, {"raw": raw, "overlay": overlay}, instruction
            ),
        }
        calls, errors, labels = {}, {}, []
        for k, f in futures.items():
            try:
                res = f.result()
            except ReasonerError as e:
                errors[k] = str(e)
                continue
            if k == "trays":
                res, labels = res
                if res is None:  # no tray outlines: nothing to ask
                    continue
            calls[k] = res
            if res["answer"] is None:
                errors[k] = "unparsable answer: " + res["text"][:300]
        if not calls:
            raise ReasonerError("; ".join(f"{k}: {v}" for k, v in errors.items()))
        answer = {k: v["answer"] for k, v in calls.items()}
        check = compare_check(answer.get("trays"), labels, answer.get("scene"), obs)
        if "trays" not in calls and "trays" not in errors:
            check.update(trays=[], trays_agree=True)
        plan = answer.get("plan")
        return {
            "schema": SCHEMA,
            "frame_id": obs["frame_id"],
            "observation_timestamp": obs["timestamp"],
            "timestamp": round(time.time(), 3),
            "model": next(iter(calls.values()))["model"],
            "latency_ms": round((time.time() - t0) * 1000),
            "calls": {k: {"ms": v["ms"], "usage": v["usage"]} for k, v in calls.items()},
            "instruction": instruction,
            "ok": not errors,
            "errors": errors or None,
            "check": check,
            "plan": plan,
            "next_action": ground(plan, obs, check)
            if plan
            else {"valid": False, "reason": "plan failed"},
            "robot_motion_enabled": False,
        }
