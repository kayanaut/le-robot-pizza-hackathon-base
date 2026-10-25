"""Station configuration (config/station.toml) with defaults for every optional value."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "station.toml"


@dataclass
class CameraConfig:
    device: str = (
        "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._KD-USB_Cameras_KD-USB_Cameras-video-index0"
    )
    width: int = 1280
    height: int = 720
    fourcc: str = "MJPG"


@dataclass
class SceneConfig:
    pizza_diameter_mm: float = 280.0
    pizza_diameter_sigma_mm: float = 10.0  # how much we trust the value above
    pizza_edge_height_mm: float = 10.0  # height of the visible crust outline
    pizza_surface_height_mm: float = 15.0  # sauce surface = placement height
    tray_content_height_mm: float = 25.0  # top of the ingredients in a tray
    target_offset_fraction: float = 0.55  # side targets at this fraction of the radius
    ingredients: tuple[str, ...] = ("salami", "mushrooms", "cucumber", "cheese")
    workspace_x_mm: tuple[float, float] = (-300.0, 330.0)
    workspace_y_mm: tuple[float, float] = (-420.0, 40.0)
    exclude_mm: tuple[tuple[float, float, float, float], ...] = ()  # never searched
    robot_base_mm: tuple[float, float, float, float] | None = None  # fixed base footprint
    # white table areas (table-frame rectangles x0, y0, x1, y1) used as the colour reference
    white_reference_mm: tuple[tuple[float, float, float, float], ...] = (
        (290.0, -330.0, 360.0, -120.0),
        (150.0, -440.0, 280.0, -400.0),
        (-260.0, -440.0, -130.0, -400.0),
    )


@dataclass
class Mark:
    name: str
    px_hint: tuple[float, float]  # approximate pixel position, refined automatically


@dataclass
class LineHint:
    name: str
    p0: tuple[float, float]
    p1: tuple[float, float]
    polarity: int = 0  # +1: image gets brighter along the left-hand normal, -1 darker, 0 any
    halfwidth: float = 12.0
    skip: tuple[tuple[float, float], ...] = ()  # fractions along p0->p1 to ignore (occluders)


@dataclass
class ReasonerConfig:
    base_url: str = "https://api.tokenfactory.nebius.com/v1"
    model: str = "openbmb/MiniCPM-V-4_5"
    key_env: str = "NEBIUS_TOKEN_FACTORY_KEY"
    key_file: Path = ROOT / "token-factory" / "VLA-model-settings" / "keys.txt"
    images: tuple[str, ...] = ("raw", "overlay")
    image_width: int = 960
    temperature: float = 0.2
    max_tokens: int = 1200
    timeout_s: float = 60.0


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    marks: dict[str, Mark] = field(default_factory=dict)
    origin_mark: str = "R"
    axis_mark: str = "F"  # +y points from this mark toward the origin
    distances_mm: list[tuple[str, str, float]] = field(default_factory=list)
    # approximate edge-to-edge distances (line a, line b, mm, sigma), e.g. from setup photos
    line_distances_mm: list[tuple[str, str, float, float]] = field(default_factory=list)
    line_hints: dict[str, LineHint] = field(default_factory=dict)
    reasoner: ReasonerConfig = field(default_factory=ReasonerConfig)
    calibration_file: Path = ROOT / "config" / "calibration.json"
    source: Path | None = None


def _tuple2(v):
    return tuple(float(x) for x in v)


def load(path: Path | str | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    raw = tomllib.loads(path.read_text()) if path.exists() else {}
    cfg = Config(source=path if path.exists() else None)
    cam = raw.get("camera", {})
    cfg.camera = CameraConfig(
        **{k: cam[k] for k in ("device", "width", "height", "fourcc") if k in cam}
    )
    sc = raw.get("scene", {})
    s = SceneConfig()
    for k in (
        "pizza_diameter_mm",
        "pizza_diameter_sigma_mm",
        "pizza_edge_height_mm",
        "pizza_surface_height_mm",
        "tray_content_height_mm",
        "target_offset_fraction",
    ):
        if k in sc:
            setattr(s, k, float(sc[k]))
    if "ingredients" in sc:
        s.ingredients = tuple(sc["ingredients"])
    if "workspace_x_mm" in sc:
        s.workspace_x_mm = _tuple2(sc["workspace_x_mm"])
    if "workspace_y_mm" in sc:
        s.workspace_y_mm = _tuple2(sc["workspace_y_mm"])
    if "white_reference_mm" in sc:
        s.white_reference_mm = tuple(_tuple2(r) for r in sc["white_reference_mm"])
    if "exclude_mm" in sc:
        s.exclude_mm = tuple(_tuple2(r) for r in sc["exclude_mm"])
    if "robot_base_mm" in sc:
        s.robot_base_mm = _tuple2(sc["robot_base_mm"])
    cfg.scene = s
    frame = raw.get("frame", {})
    cfg.origin_mark = frame.get("origin_mark", cfg.origin_mark)
    cfg.axis_mark = frame.get("axis_mark", cfg.axis_mark)
    for name, m in raw.get("marks", {}).items():
        cfg.marks[name] = Mark(name, _tuple2(m["px_hint"]))
    for a, b, d in raw.get("measurements", {}).get("distances_mm", []):
        cfg.distances_mm.append((str(a), str(b), float(d)))
    for a, b, d, s in raw.get("measurements", {}).get("line_distances_mm", []):
        cfg.line_distances_mm.append((str(a), str(b), float(d), float(s)))
    if "pizza_diameter_mm" in raw.get("measurements", {}):
        s.pizza_diameter_mm = float(raw["measurements"]["pizza_diameter_mm"])
        s.pizza_diameter_sigma_mm = float(raw["measurements"].get("pizza_diameter_sigma_mm", 3.0))
    for name, ln in raw.get("bootstrap", {}).get("lines", {}).items():
        cfg.line_hints[name] = LineHint(
            name,
            _tuple2(ln["p0"]),
            _tuple2(ln["p1"]),
            int(ln.get("polarity", 0)),
            float(ln.get("halfwidth", 12.0)),
            tuple(_tuple2(k) for k in ln.get("skip", [])),
        )
    rs = raw.get("reasoner", {})
    r = ReasonerConfig()
    for k in ("base_url", "model", "key_env"):
        if k in rs:
            setattr(r, k, str(rs[k]))
    for k, typ in (("image_width", int), ("max_tokens", int)):
        if k in rs:
            setattr(r, k, typ(rs[k]))
    for k in ("temperature", "timeout_s"):
        if k in rs:
            setattr(r, k, float(rs[k]))
    if "images" in rs:
        r.images = tuple(rs["images"])
    if "key_file" in rs:
        r.key_file = (path.parent / rs["key_file"]).resolve()
    cfg.reasoner = r
    if "calibration_file" in raw.get("paths", {}):
        cfg.calibration_file = (path.parent / raw["paths"]["calibration_file"]).resolve()
    return cfg
