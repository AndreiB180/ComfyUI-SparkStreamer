"""Camera trajectories for SparkStreamer.

SparkStreamer is conditioned on one absolute camera-to-world (c2w) matrix per
output frame, OpenCV convention: x right, y down, z forward. Only the motion
relative to the first frame matters (the model rebases on frame 0), so every
trajectory here starts at the identity.

Translation units follow the training data (SolarWM-Data): ordinary walking or
dolly shots move about 1-4 units per second, slow pans turn a few degrees per
second.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PRESETS = (
    "static",
    "push_in",
    "pull_out",
    "truck_left",
    "truck_right",
    "crane_up",
    "crane_down",
    "pan_left",
    "pan_right",
    "tilt_up",
    "tilt_down",
    "orbit_left",
    "orbit_right",
)

EASINGS = ("linear", "ease_in_out", "ease_in", "ease_out")


def _ease(u: np.ndarray, kind: str) -> np.ndarray:
    if kind == "linear":
        return u
    if kind == "ease_in":
        return u * u
    if kind == "ease_out":
        return 1.0 - (1.0 - u) ** 2
    if kind == "ease_in_out":
        return 0.5 - 0.5 * np.cos(np.pi * u)
    raise ValueError(f"unknown easing {kind!r}; expected one of {EASINGS}")


def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def frame_count(seconds: float, fps: float) -> int:
    """Frames of a clip of `seconds` at `fps`, counting the first frame; at least 22 (model minimum)."""
    return max(22, int(round(seconds * fps)) + 1)


def preset_trajectory(
    preset: str,
    frames: int,
    fps: float = 24.0,
    speed: float = 1.5,
    degrees_per_second: float = 6.0,
    orbit_radius: float = 4.0,
    easing: str = "linear",
) -> np.ndarray:
    """Return a float64 [frames, 4, 4] c2w trajectory for one named camera move.

    speed: translation units per second (push/pull/truck/crane).
    degrees_per_second: rotation rate (pan/tilt/orbit).
    orbit_radius: distance to the orbit centre, which lies straight ahead.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown camera preset {preset!r}; expected one of {PRESETS}")
    if frames < 2:
        raise ValueError("a trajectory needs at least 2 frames")
    duration = (frames - 1) / float(fps)
    u = _ease(np.linspace(0.0, 1.0, frames), easing)
    distance = speed * duration * u
    angle = np.radians(degrees_per_second * duration) * u
    c2w = np.tile(np.eye(4, dtype=np.float64), (frames, 1, 1))
    for i in range(frames):
        d, a = float(distance[i]), float(angle[i])
        if preset == "push_in":
            c2w[i, 2, 3] = d
        elif preset == "pull_out":
            c2w[i, 2, 3] = -d
        elif preset == "truck_left":
            c2w[i, 0, 3] = -d
        elif preset == "truck_right":
            c2w[i, 0, 3] = d
        elif preset == "crane_up":
            c2w[i, 1, 3] = -d  # y points down
        elif preset == "crane_down":
            c2w[i, 1, 3] = d
        elif preset == "pan_left":
            c2w[i, :3, :3] = rot_y(-a)
        elif preset == "pan_right":
            c2w[i, :3, :3] = rot_y(a)
        elif preset == "tilt_up":
            c2w[i, :3, :3] = rot_x(a)
        elif preset == "tilt_down":
            c2w[i, :3, :3] = rot_x(-a)
        elif preset in ("orbit_left", "orbit_right"):
            # Circle around a point `orbit_radius` ahead, always looking at it.
            # orbit_right moves the camera to +x and turns it left.
            sign = 1.0 if preset == "orbit_right" else -1.0
            rotation = rot_y(-sign * a)
            target = np.array([0.0, 0.0, orbit_radius])
            c2w[i, :3, :3] = rotation
            c2w[i, :3, 3] = target - rotation @ np.array([0.0, 0.0, orbit_radius])
    return c2w


def compose(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Apply `second`'s motion in the moving frame of `first` (per-frame product)."""
    if first.shape != second.shape:
        raise ValueError(f"camera lengths differ: {first.shape[0]} vs {second.shape[0]} frames")
    return np.einsum("nij,njk->nik", first, second)


def rebase(c2w: np.ndarray) -> np.ndarray:
    """Express a trajectory relative to its first frame (frame 0 becomes the identity)."""
    return np.einsum("ij,njk->nik", np.linalg.inv(c2w[0]), c2w)


def _as_4x4(matrices: np.ndarray, source: Path) -> np.ndarray:
    if matrices.ndim == 3 and matrices.shape[1:] == (3, 4):
        bottom = np.tile(np.array([[[0, 0, 0, 1]]], dtype=np.float64), (matrices.shape[0], 1, 1))
        matrices = np.concatenate([matrices, bottom], axis=1)
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise ValueError(f"{source}: expected [N,4,4] (or [N,3,4]) matrices, got {matrices.shape}")
    if not np.isfinite(matrices).all():
        raise ValueError(f"{source}: non-finite camera values")
    return matrices


def load_trajectory(path: str, kind: str = "c2w", unit_scale: float = 1.0) -> np.ndarray:
    """Load [N,4,4] matrices from .npy, .npz (keys c2w or w2c) or .json (nested lists).

    kind: "c2w" or "w2c" for .npy / .json files (an .npz names its own key).
    The result is rebased on its first frame and translation is multiplied by unit_scale.
    """
    source = Path(path).expanduser()
    if kind not in ("c2w", "w2c"):
        raise ValueError("kind must be c2w or w2c")
    if source.suffix == ".npz":
        with np.load(source, allow_pickle=False) as data:
            if "c2w" in data:
                matrices, kind = np.asarray(data["c2w"], dtype=np.float64), "c2w"
            elif "w2c" in data:
                matrices, kind = np.asarray(data["w2c"], dtype=np.float64), "w2c"
            else:
                raise ValueError(f"{source}: expected an array named c2w or w2c")
    elif source.suffix == ".npy":
        matrices = np.load(source, allow_pickle=False).astype(np.float64)
    elif source.suffix == ".json":
        matrices = np.asarray(json.loads(source.read_text()), dtype=np.float64)
    else:
        raise ValueError(f"{source}: use .npy, .npz or .json")
    matrices = _as_4x4(matrices, source)
    if kind == "w2c":
        matrices = np.linalg.inv(matrices)
    out = rebase(matrices)
    out[:, :3, 3] *= float(unit_scale)
    out[:, 3] = (0.0, 0.0, 0.0, 1.0)
    return out


def resample(c2w: np.ndarray, frames: int) -> np.ndarray:
    """Resample a trajectory to `frames` rows (linear translation, nearest rotation blend via SVD)."""
    if c2w.shape[0] == frames:
        return c2w.copy()
    src = np.linspace(0.0, c2w.shape[0] - 1, frames)
    out = np.tile(np.eye(4, dtype=np.float64), (frames, 1, 1))
    for i, x in enumerate(src):
        lo = int(math.floor(x))
        hi = min(lo + 1, c2w.shape[0] - 1)
        w = x - lo
        out[i, :3, 3] = (1 - w) * c2w[lo, :3, 3] + w * c2w[hi, :3, 3]
        blend = (1 - w) * c2w[lo, :3, :3] + w * c2w[hi, :3, :3]
        u, _, vt = np.linalg.svd(blend)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vt
        out[i, :3, :3] = rotation
    return out


def describe(c2w: np.ndarray, fps: float) -> str:
    rel = rebase(c2w)
    travel = float(np.linalg.norm(rel[-1, :3, 3]))
    forward = rel[:, :3, 2]
    turn = float(np.degrees(np.arccos(np.clip(forward @ forward[0], -1.0, 1.0))).max())
    seconds = (c2w.shape[0] - 1) / fps
    return f"{c2w.shape[0]} frames ({seconds:.2f} s at {fps:g} fps), end offset {travel:.2f} units, max turn {turn:.1f} deg"
