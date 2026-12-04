"""ComfyUI nodes for SparkStreamer (image + caption + camera -> video with stereo audio)."""

from __future__ import annotations

import io
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import camera as cam
from . import runner

MODEL_FPS = 24.0
CATEGORY = "SparkStreamer"

try:  # ComfyUI >= 0.3.3x has a VIDEO type
    from comfy_api.input_impl import VideoFromFile  # type: ignore
except Exception:  # pragma: no cover - older ComfyUI
    VideoFromFile = None


def _env(name: str) -> str:
    return os.environ.get(name, "")


class SparkStreamerModel:
    """Where the model and the code live, and how to run them. Nothing is loaded here."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "repo": ("STRING", {"default": _env("SPARKSTREAMER_REPO"), "tooltip": "SparkDiffusion checkout (github.com/AlibabaResearch/SparkDiffusion)"}),
                "base": ("STRING", {"default": _env("SPARKSTREAMER_BASE"), "tooltip": "MiniMax-H3 converted with scripts/sparkstreamer/convert_h3_training_weights.py"}),
                "package": ("STRING", {"default": _env("SPARKSTREAMER_PACKAGE"), "tooltip": "download of alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8"}),
                "python": ("STRING", {"default": _env("SPARKSTREAMER_PYTHON"), "tooltip": "python of the SparkStreamer trainer environment (empty = ComfyUI's own python)"}),
                "gpus": ("STRING", {"default": _env("SPARKSTREAMER_GPUS") or "0,1,2,3,4,5,6,7", "tooltip": "CUDA device ids; one sequence-parallel (native) or tensor-parallel (vllm) rank per GPU"}),
                "backend": (["native", "vllm"], {"default": "native"}),
                "weights": (["live", "ema"], {"default": "live", "tooltip": "live = adapter.pt, the released model; ema = ema.pt, for comparison"}),
            },
            "optional": {
                "vllm_python": ("STRING", {"default": _env("SPARKSTREAMER_VLLM_PYTHON"), "tooltip": "python of the vLLM-Omni serving environment (backend=vllm)"}),
                "work_root": ("STRING", {"default": _env("SPARKSTREAMER_WORK_ROOT"), "tooltip": "inputs, condition cache, outputs and logs (default: next to the package)"}),
                "vllm_quant": (["auto", "off", "on"], {"default": "auto"}),
                "vllm_opt": (["off", "on"], {"default": "off"}),
            },
        }

    RETURN_TYPES = ("SPARKSTREAMER_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, repo, base, package, python, gpus, backend, weights,
              vllm_python="", work_root="", vllm_quant="auto", vllm_opt="off"):
        settings = runner.Settings(
            repo=repo, base=base, package=package, python=python, gpus=gpus, backend=backend,
            vllm_python=vllm_python, weights=weights, work_root=work_root,
            vllm_quant=vllm_quant, vllm_opt=vllm_opt,
        )
        runner.check_settings(settings.resolved())
        return (settings,)


def _camera(c2w: np.ndarray, fps: float = MODEL_FPS) -> dict:
    return {"c2w": np.ascontiguousarray(c2w, dtype=np.float64), "fps": float(fps)}


class SparkStreamerCameraPreset:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (list(cam.PRESETS), {"default": "push_in"}),
                "seconds": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 60.0, "step": 0.25, "tooltip": "clip length; the model runs at 24 fps"}),
                "speed": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 20.0, "step": 0.05, "tooltip": "units per second for push/pull/truck/crane (training data: about 1-4 for walking or dolly shots)"}),
                "degrees_per_second": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 90.0, "step": 0.5, "tooltip": "for pan/tilt/orbit"}),
                "orbit_radius": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 100.0, "step": 0.1}),
                "easing": (list(cam.EASINGS), {"default": "ease_in_out"}),
            }
        }

    RETURN_TYPES = ("SPARKSTREAMER_CAMERA", "STRING")
    RETURN_NAMES = ("camera", "summary")
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, preset, seconds, speed, degrees_per_second, orbit_radius, easing):
        frames = cam.frame_count(seconds, MODEL_FPS)
        c2w = cam.preset_trajectory(preset, frames, MODEL_FPS, speed, degrees_per_second, orbit_radius, easing)
        return (_camera(c2w), f"{preset}: " + cam.describe(c2w, MODEL_FPS))


class SparkStreamerCameraCombine:
    """Run two moves at once, e.g. push_in + pan_left. Both must have the same length."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"camera_a": ("SPARKSTREAMER_CAMERA",), "camera_b": ("SPARKSTREAMER_CAMERA",)}}

    RETURN_TYPES = ("SPARKSTREAMER_CAMERA", "STRING")
    RETURN_NAMES = ("camera", "summary")
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, camera_a, camera_b):
        c2w = cam.compose(camera_a["c2w"], camera_b["c2w"])
        return (_camera(c2w), cam.describe(c2w, MODEL_FPS))


class SparkStreamerCameraFromFile:
    """Load a trajectory (.npy / .npz / .json, [N,4,4] or [N,3,4]), e.g. exported from Blender or estimated from a video."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "path": ("STRING", {"default": ""}),
                "kind": (["c2w", "w2c"], {"default": "c2w", "tooltip": "for .npy/.json; an .npz names its own key"}),
                "unit_scale": ("FLOAT", {"default": 1.0, "min": 0.001, "max": 1000.0, "step": 0.01, "tooltip": "multiplies translation"}),
                "seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 60.0, "step": 0.25, "tooltip": "0 = one frame per row of the file"}),
            }
        }

    RETURN_TYPES = ("SPARKSTREAMER_CAMERA", "STRING")
    RETURN_NAMES = ("camera", "summary")
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, path, kind, unit_scale, seconds):
        c2w = cam.load_trajectory(path, kind, unit_scale)
        if seconds > 0:
            c2w = cam.resample(c2w, cam.frame_count(seconds, MODEL_FPS))
        if c2w.shape[0] < runner.MIN_FRAMES:
            raise ValueError(f"the trajectory has {c2w.shape[0]} rows; the model needs at least {runner.MIN_FRAMES}")
        return (_camera(c2w), cam.describe(c2w, MODEL_FPS))

    @classmethod
    def IS_CHANGED(cls, path, kind, unit_scale, seconds):
        try:
            return f"{path}:{os.path.getmtime(path)}:{kind}:{unit_scale}:{seconds}"
        except OSError:
            return float("nan")


def _png_bytes(image: torch.Tensor) -> bytes:
    array = (image[0].detach().cpu().float().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array[..., :3]).save(buffer, format="PNG")
    return buffer.getvalue()


def _read_frames(path: str, first_only: bool) -> torch.Tensor:
    frames = []
    try:
        import av  # PyAV ships with ComfyUI

        with av.open(path) as container:
            for frame in container.decode(video=0):
                frames.append(frame.to_ndarray(format="rgb24"))
                if first_only:
                    break
    except ImportError:
        import imageio.v3 as iio

        for frame in iio.imiter(path):
            frames.append(frame[..., :3])
            if first_only:
                break
    stacked = np.stack(frames).astype(np.float32) / 255.0
    return torch.from_numpy(stacked)


def _read_wav(path: str) -> dict:
    """Read a PCM16/PCM24/PCM32/float32 WAV into ComfyUI's AUDIO dict."""
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path} is not a WAV file")
    pos, fmt, fmt_body, raw = 12, None, b"", None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt, fmt_body = struct.unpack("<HHIIHH", body[:16]), body
        elif cid == b"data":
            raw = body
        pos += 8 + size + (size & 1)
    if fmt is None or raw is None:
        raise ValueError(f"{path}: missing fmt or data chunk")
    tag, channels, rate, _, _, bits = fmt
    if tag == 0xFFFE and len(fmt_body) >= 26:  # WAVE_FORMAT_EXTENSIBLE: the sub-format GUID starts with the tag
        tag = struct.unpack("<H", fmt_body[24:26])[0]
    if tag == 3 and bits == 32:
        samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif tag == 1 and bits == 16:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif tag == 1 and bits == 32:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif tag == 1 and bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16))
        ints = np.where(ints & 0x800000, ints - 0x1000000, ints)
        samples = ints.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"{path}: unsupported WAV format tag={tag} bits={bits}")
    waveform = torch.from_numpy(samples.reshape(-1, channels).T.copy()).unsqueeze(0)
    return {"waveform": waveform, "sample_rate": int(rate)}


class SparkStreamerGenerate:
    """Generate a video with its stereo audio from a first image, a caption and a camera path."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SPARKSTREAMER_MODEL",),
                "image": ("IMAGE", {"tooltip": "first frame; resized (stretched) to 1344x768"}),
                "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "describe the scene and its sound, like the captions of the training data"}),
                "camera": ("SPARKSTREAMER_CAMERA",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "return_frames": ("BOOLEAN", {"default": True, "tooltip": "off: return only the first frame as IMAGE (long clips take several GB as frames)"}),
            }
        }

    _video = VideoFromFile is not None
    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "FLOAT") + (("VIDEO",) if _video else ())
    RETURN_NAMES = ("frames", "audio", "video_path", "fps") + (("video",) if _video else ())
    FUNCTION = "generate"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def generate(self, model, image, prompt, camera, seed, return_frames):
        import comfy.model_management as mm
        import comfy.utils

        bar = {"bar": None}

        def progress(done, total):
            if bar["bar"] is None:
                bar["bar"] = comfy.utils.ProgressBar(total)
            bar["bar"].update_absolute(done, total)

        result = runner.generate(
            model, _png_bytes(image), prompt, camera["c2w"], fps=camera.get("fps", MODEL_FPS),
            seed=int(seed), log=lambda line: print(f"[SparkStreamer] {line}", flush=True),
            progress=progress, cancelled=mm.processing_interrupted,
        )
        frames = _read_frames(result.mp4, first_only=not return_frames)
        audio = _read_wav(result.wav)
        ui = {}
        try:
            import folder_paths

            subfolder = "sparkstreamer"
            target_dir = Path(folder_paths.get_output_directory()) / subfolder
            target_dir.mkdir(parents=True, exist_ok=True)
            name = f"{result.key}_{model.backend}_{model.weights}_seed{seed}.mp4"
            shutil.copyfile(result.av_mp4, target_dir / name)
            ui = {"images": [{"filename": name, "subfolder": subfolder, "type": "output"}], "animated": (True,)}
        except Exception as exc:  # preview only
            print(f"[SparkStreamer] preview copy skipped: {exc}", flush=True)
        outputs = (frames, audio, result.av_mp4, float(result.fps))
        if self._video:
            outputs = outputs + (VideoFromFile(result.av_mp4),)
        return {"ui": ui, "result": outputs}


NODE_CLASS_MAPPINGS = {
    "SparkStreamerModel": SparkStreamerModel,
    "SparkStreamerCameraPreset": SparkStreamerCameraPreset,
    "SparkStreamerCameraCombine": SparkStreamerCameraCombine,
    "SparkStreamerCameraFromFile": SparkStreamerCameraFromFile,
    "SparkStreamerGenerate": SparkStreamerGenerate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SparkStreamerModel": "SparkStreamer Model",
    "SparkStreamerCameraPreset": "SparkStreamer Camera (Preset)",
    "SparkStreamerCameraCombine": "SparkStreamer Camera (Combine)",
    "SparkStreamerCameraFromFile": "SparkStreamer Camera (From File)",
    "SparkStreamerGenerate": "SparkStreamer Generate (Image to Video+Audio)",
}
