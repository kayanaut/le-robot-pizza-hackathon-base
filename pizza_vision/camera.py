"""Frame sources (V4L2 camera, image files, videos) and V4L2 control access."""

import ctypes
import fcntl
import glob
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

# ------------------------------------------------------------------ V4L2 controls (ioctl)


class _QueryCtrl(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("name", ctypes.c_char * 32),
        ("minimum", ctypes.c_int32),
        ("maximum", ctypes.c_int32),
        ("step", ctypes.c_int32),
        ("default_value", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class _Ctrl(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint32), ("value", ctypes.c_int32)]


def _iowr(nr: int, size: int) -> int:
    return (3 << 30) | (size << 16) | (ord("V") << 8) | nr


_QUERYCTRL = _iowr(36, ctypes.sizeof(_QueryCtrl))
_G_CTRL = _iowr(27, ctypes.sizeof(_Ctrl))
_S_CTRL = _iowr(28, ctypes.sizeof(_Ctrl))
_NEXT = 0x80000000


def list_controls(device: str) -> dict[str, dict]:
    """{name: {id, min, max, default, value}} for the integer/bool/menu controls."""
    fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
    out = {}
    try:
        q = _QueryCtrl()
        q.id = _NEXT
        while True:
            try:
                fcntl.ioctl(fd, _QUERYCTRL, q)
            except OSError:
                break
            if not q.flags & 0x1 and q.type in (1, 2, 3):
                c = _Ctrl(q.id, 0)
                try:
                    fcntl.ioctl(fd, _G_CTRL, c)
                    val = c.value
                except OSError:
                    val = None
                out[q.name.decode()] = {
                    "id": q.id,
                    "min": q.minimum,
                    "max": q.maximum,
                    "default": q.default_value,
                    "value": val,
                }
            q.id |= _NEXT
    finally:
        os.close(fd)
    return out


def set_control(device: str, name: str, value: int) -> int:
    ctrls = list_controls(device)
    if name not in ctrls:
        raise KeyError(f"{device} has no control {name!r}; has {sorted(ctrls)}")
    fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
    try:
        fcntl.ioctl(fd, _S_CTRL, _Ctrl(ctrls[name]["id"], int(value)))
        c = _Ctrl(ctrls[name]["id"], 0)
        fcntl.ioctl(fd, _G_CTRL, c)
        return c.value
    finally:
        os.close(fd)


def snapshot_controls(device: str) -> dict[str, int]:
    return {k: v["value"] for k, v in list_controls(device).items() if v["value"] is not None}


# manual value -> (its automatic-mode control, the mode value that makes it writable)
_MANUAL_PAIRS = {
    "White Balance Temperature": ("White Balance, Automatic", 0),
    "Exposure Time, Absolute": ("Auto Exposure", 1),
}


def apply_controls(device: str, values: dict[str, int]) -> dict[str, int]:
    """Write saved control values back exactly.

    The driver ignores manual exposure/white-balance values while their automatic mode is
    on, so each manual value is written under its manual mode first and the saved mode
    (possibly automatic again) is set afterwards.
    """
    done = {}
    for manual, (auto, manual_mode) in _MANUAL_PAIRS.items():
        if manual in values:
            try:
                set_control(device, auto, manual_mode)
                done[manual] = set_control(device, manual, values[manual])
            except (OSError, KeyError):
                pass
    autos = {a for a, _ in _MANUAL_PAIRS.values()}
    for name in sorted(values, key=lambda n: n in autos):  # automatic modes last
        if name in _MANUAL_PAIRS:
            continue
        try:
            done[name] = set_control(device, name, values[name])
        except (OSError, KeyError):
            pass
    return done


def restore_defaults(device: str) -> dict[str, int]:
    """Put every control back to its driver default (auto exposure, auto white balance...)."""
    done = {}
    ctrls = list_controls(device)
    # automatic modes first, so dependent manual controls are writable/ignored as intended
    order = sorted(ctrls, key=lambda n: 0 if "Auto" in n or "Automatic" in n else 1)
    for name in order:
        c = ctrls[name]
        if c["value"] != c["default"]:
            try:
                done[name] = set_control(device, name, c["default"])
            except OSError:
                pass
    return done


# ------------------------------------------------------------------ frame sources


class Camera:
    """V4L2 camera read by a background thread, so `latest()` never returns a stale buffer."""

    def __init__(self, device: str, width: int = 1280, height: int = 720, fourcc: str = "MJPG"):
        self.device = device
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"cannot open camera {device} (unplugged, or held by another "
                "program such as lerobot-record, Station or a browser?)"
            )
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self._n = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        t0 = time.time()
        while self._frame is None and time.time() - t0 < 5:
            time.sleep(0.02)
        if self._frame is None:
            raise RuntimeError(f"camera {device} opened but delivers no frames")
        h, w = self._frame.shape[:2]
        if (w, h) != (width, height):
            print(f"warning: asked {width}x{height}, camera gives {w}x{h}")

    def _run(self):
        fails = 0
        while not self._stop.is_set():
            ok, f = self.cap.read()
            if not ok:
                fails += 1
                if fails > 50:
                    time.sleep(0.5)
                continue
            fails = 0
            with self._lock:
                self._frame, self._t = f, time.time()
                self._n += 1

    def latest(self) -> tuple[np.ndarray, float, int]:
        """(frame, capture time, frame counter) of the newest frame."""
        with self._lock:
            return self._frame.copy(), self._t, self._n

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.cap.release()


class FileSource:
    """Images (file, glob or directory) or a video, looped; same interface as Camera."""

    def __init__(self, spec: str, loop: bool = True):
        p = Path(spec)
        self.video = None
        if p.is_dir():
            self.files = sorted(
                str(f) for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")
            )
        elif p.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov"):
            self.files = []
            self.video = cv2.VideoCapture(str(p))
        else:
            self.files = sorted(glob.glob(spec))
        if not self.files and self.video is None:
            raise FileNotFoundError(f"no images in {spec}")
        self.loop = loop
        self.i = 0
        self.device = spec

    def latest(self) -> tuple[np.ndarray, float, int]:
        if self.video is not None:
            ok, f = self.video.read()
            if not ok and self.loop:
                self.video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, f = self.video.read()
            if not ok:
                raise StopIteration
        else:
            if self.i >= len(self.files):
                if not self.loop:
                    raise StopIteration
                self.i = 0
            f = cv2.imread(self.files[self.i])
        self.i += 1
        return f, time.time(), self.i

    def close(self):
        if self.video is not None:
            self.video.release()


def open_source(spec: str | None, cfg_camera) -> "Camera | FileSource":
    spec = spec or cfg_camera.device
    if spec.startswith("/dev/") or spec.isdigit():
        dev = f"/dev/video{spec}" if spec.isdigit() else spec
        return Camera(dev, cfg_camera.width, cfg_camera.height, cfg_camera.fourcc)
    return FileSource(spec)
