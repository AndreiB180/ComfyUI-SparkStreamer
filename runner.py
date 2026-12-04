"""Run the released SparkStreamer model on one image + caption + camera trajectory.

This module does not import ComfyUI, so it also works from the command line:

    python runner.py --repo /path/to/SparkDiffusion --base /path/to/converted-MiniMax-H3 \
        --package /path/to/SparkStreamer-H3-33B-158F-4Step-FP8 --image first.png \
        --prompt "..." --camera push_in --seconds 5 --gpus 0,1,2,3

It drives the commands documented in SparkDiffusion docs/inference.md
("Released weights"): the native `sparkstreamer infer` source-length path, or
the native prepare phase followed by scripts/sparkstreamer/vllm_infer.py. The
input is written as one `input_kind: demo` plan row (image, c2w trajectory and
caption files), which the SparkDiffusion code prepares with fixed intrinsics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

CONFIG = "sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-sgfplus-source-length-sp8.yaml"
RELEASE_DIR = "SparkStreamer-H3-33B-158F-4Step-FP8"
RELEASE_STEP = 600
SILENCE = "h3_silence_153_158_170.safetensors"
CONTRACT = "encoder_contract.json"
DATASET = "comfyui"
MIN_FRAMES = 22
STREAM_DECODE_FRAMES = 960

Log = Callable[[str], None]
Progress = Callable[[int, int], None]


@dataclass
class Settings:
    repo: str
    base: str
    package: str
    python: str = ""
    gpus: str = "0,1,2,3,4,5,6,7"
    backend: str = "native"  # native | vllm
    vllm_python: str = ""
    weights: str = "live"  # live (adapter.pt, the released model) | ema
    work_root: str = ""
    vllm_quant: str = "auto"
    vllm_opt: str = "off"
    vllm_provider: str = "auto"
    extra_env: dict = field(default_factory=dict)

    def resolved(self) -> "Settings":
        s = Settings(**{k: getattr(self, k) for k in self.__dataclass_fields__})
        s.repo = str(Path(s.repo).expanduser().resolve())
        s.base = str(Path(s.base).expanduser().resolve())
        s.package = str(Path(s.package).expanduser().resolve())
        s.python = s.python or sys.executable
        s.work_root = str(
            Path(s.work_root).expanduser().resolve()
            if s.work_root
            else Path(s.package).parent / "sparkstreamer-comfyui"
        )
        return s


@dataclass
class Result:
    key: str
    av_mp4: str
    mp4: str
    wav: str
    fps: float
    frames: int
    seconds: float
    log: str


class SparkStreamerError(RuntimeError):
    pass


def release_files(package: str) -> dict:
    """Locate checkpoint, silence latents and encoder contract.

    Accepts the flat layout of the Hugging Face repository (all files at the
    root) and the nested layout of docs/inference.md (support/ + checkpoint dir).
    """
    root = Path(package)
    candidates = [root / RELEASE_DIR, root]
    checkpoint = next((c for c in candidates if (c / "COMPLETE.json").is_file()), None)
    if checkpoint is None:
        raise SparkStreamerError(
            f"No COMPLETE.json under {root} or {root / RELEASE_DIR}: point 'package' at the "
            "downloaded alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8 directory"
        )

    def find(name: str) -> Path:
        for folder in (root / "support", root, checkpoint, checkpoint / "support"):
            if (folder / name).is_file():
                return folder / name
        raise SparkStreamerError(f"{name} not found under {root}")

    return {
        "checkpoint": checkpoint,
        "silence": find(SILENCE),
        "contract": find(CONTRACT),
    }


def check_settings(s: Settings) -> dict:
    repo = Path(s.repo)
    if not (repo / CONFIG).is_file():
        raise SparkStreamerError(f"{repo} is not a SparkDiffusion checkout ({CONFIG} missing)")
    base = Path(s.base)
    for sub in ("transformer", "vae", "audio_vae", "text_encoder"):
        if not (base / sub).exists():
            raise SparkStreamerError(
                f"{base} has no {sub}/: 'base' must be the MiniMax-H3 directory converted with "
                "scripts/sparkstreamer/convert_h3_training_weights.py"
            )
    files = release_files(s.package)
    weights = {"live": "adapter.pt", "ema": "ema.pt"}[s.weights]
    if not (files["checkpoint"] / weights).is_file():
        raise SparkStreamerError(f"{files['checkpoint'] / weights} is missing (weights={s.weights})")
    if s.backend not in ("native", "vllm"):
        raise SparkStreamerError("backend must be native or vllm")
    if s.backend == "vllm" and not s.vllm_python:
        raise SparkStreamerError("backend=vllm needs the Python of the serving environment (vllm_python)")
    gpus = [g for g in s.gpus.split(",") if g.strip()]
    if not gpus:
        raise SparkStreamerError("no GPUs given")
    return files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_case(work_root: Path, image_png: bytes, prompt: str, c2w: np.ndarray, fps: float) -> tuple[str, Path, Path]:
    """Write the demo inputs and a one-row plan. Returns (key, dataset_root, plan path).

    The key is a content hash, so the same inputs reuse the prepared condition.
    """
    prompt = prompt.strip()
    if not prompt:
        raise SparkStreamerError("the prompt is empty")
    c2w = np.ascontiguousarray(c2w, dtype=np.float64)
    if c2w.ndim != 3 or c2w.shape[1:] != (4, 4) or c2w.shape[0] < MIN_FRAMES:
        raise SparkStreamerError(f"camera must be [N>={MIN_FRAMES},4,4], got {c2w.shape}")
    if not np.isfinite(c2w).all():
        raise SparkStreamerError("camera has non-finite values")
    c2w[:, 3] = (0.0, 0.0, 0.0, 1.0)
    digest = hashlib.sha256()
    for part in (image_png, prompt.encode(), c2w.tobytes(), repr(float(fps)).encode()):
        digest.update(hashlib.sha256(part).digest())
    key = "c" + digest.hexdigest()[:20]
    root = work_root / "inputs"
    folder = root / key
    folder.mkdir(parents=True, exist_ok=True)
    files = {
        "image": ("source.image.png", image_png),
        "prompt": ("source.prompt.txt", (prompt + "\n").encode()),
    }
    for _, (name, data) in files.items():
        target = folder / name
        if not target.is_file() or target.read_bytes() != data:
            target.write_bytes(data)
    camera = folder / "source.camera.npy"
    if not camera.is_file() or not np.array_equal(np.load(camera), c2w):
        np.save(camera, c2w)
    row = {
        "key": key,
        "dataset": DATASET,
        "input_kind": "demo",
        "num_frames": int(c2w.shape[0]),
        "fps": float(fps),
        "caption": prompt,
        "image": f"{key}/source.image.png",
        "image_sha256": _sha256(folder / "source.image.png"),
        "camera": f"{key}/source.camera.npy",
        "camera_sha256": _sha256(camera),
        "prompt": f"{key}/source.prompt.txt",
        "prompt_sha256": _sha256(folder / "source.prompt.txt"),
    }
    plans = work_root / "plans"
    plans.mkdir(parents=True, exist_ok=True)
    plan = plans / f"{key}.json"
    plan.write_text(json.dumps([row], indent=1) + "\n")
    return key, root, plan


# `python -m sparkstreamer` plus a cache release after the base is sharded (see that file).
NATIVE_LAUNCHER = Path(__file__).resolve().parent / "sparkstreamer_native.py"


def _torchrun(python: str, nproc: int) -> list[str]:
    return [python, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={nproc}"]


def _native_cmd(s: Settings, files: dict, plan: Path, dataset_root: Path, work: Path, out: Path,
                nproc: int, frames: int, seed: int, phase: str) -> list[str]:
    sets = {
        "model.checkpoint_path": s.base,
        "checkpoint.resume_from": str(files["checkpoint"]),
        "checkpoint.weight_source": s.weights,
        "inference.expected_step": RELEASE_STEP,
        "inference.phase": phase,
        "inference.plan": str(plan),
        "inference.dataset_root": str(dataset_root),
        "inference.work_dir": str(work),
        "data.silence_latents_path": str(files["silence"]),
        "data.encoder_contract_path": str(files["contract"]),
        "runtime.output_dir": str(out),
        "distributed.world_size": nproc,
        "distributed.sequence_parallel_size": nproc,
        "validation.noise_seed": seed,
    }
    if frames > STREAM_DECODE_FRAMES:
        sets["inference.stream_decode"] = "true"
    cmd = _torchrun(s.python, nproc) + [str(NATIVE_LAUNCHER), "infer", "--config", CONFIG]
    for k, v in sets.items():
        cmd += ["--set", f"{k}={v}"]
    return cmd


def _vllm_cmd(s: Settings, files: dict, plan: Path, work: Path, out: Path, nproc: int, seed: int) -> list[str]:
    return _torchrun(s.vllm_python, nproc) + [
        "scripts/sparkstreamer/vllm_infer.py",
        "--bundle", s.base,
        "--checkpoint", str(files["checkpoint"]),
        "--weights", s.weights,
        "--silence", str(files["silence"]),
        "--plan", str(plan),
        "--cases", str(work / "cases"),
        "--frames", "source",
        "--tp", str(nproc), "--sp", "1",
        "--quant", s.vllm_quant, "--opt", s.vllm_opt, "--provider", s.vllm_provider,
        "--seed", str(seed),
        "--output-dir", str(out),
    ]


_CHUNK = re.compile(r"chunk[= ](\d+)\s*/\s*(\d+)", re.IGNORECASE)
_SHOWN = ("PREPARE", "MODEL_READY", "CHUNK", "RESULT", "DEMO_PREPARED", "Error", "Traceback")


def _run(cmd: list[str], *, cwd: str, env: dict, log: Log, progress: Optional[Progress],
         cancelled: Optional[Callable[[], bool]], log_file: Path) -> None:
    import queue
    import threading

    log("$ " + " ".join(cmd))
    with log_file.open("a") as sink:
        sink.write("$ " + " ".join(cmd) + "\n")
        sink.flush()
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=True,
        )
        lines: "queue.Queue[Optional[str]]" = queue.Queue()

        def pump() -> None:
            assert proc.stdout is not None
            for raw in proc.stdout:
                lines.put(raw)
            lines.put(None)

        threading.Thread(target=pump, daemon=True).start()
        tail: list[str] = []
        try:
            while True:
                try:
                    raw = lines.get(timeout=1.0)
                except queue.Empty:
                    raw = ""
                if cancelled is not None and cancelled():
                    raise KeyboardInterrupt("cancelled")
                if raw is None:
                    break
                if not raw:
                    continue
                sink.write(raw)
                line = raw.rstrip()
                tail = (tail + [line])[-60:]
                if any(tag in line for tag in _SHOWN):
                    log(line[:400])
                match = _CHUNK.search(line)
                if match and progress is not None:
                    progress(int(match.group(1)), int(match.group(2)))
            code = proc.wait()
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise
    if code != 0:
        raise SparkStreamerError(
            f"command failed with exit code {code} (full log: {log_file})\n" + "\n".join(tail[-25:])
        )


def generate(
    settings: Settings,
    image_png: bytes,
    prompt: str,
    c2w: np.ndarray,
    *,
    fps: float = 24.0,
    seed: int = 42,
    log: Log = print,
    progress: Optional[Progress] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Result:
    s = settings.resolved()
    files = check_settings(s)
    work_root = Path(s.work_root)
    key, dataset_root, plan = write_case(work_root, image_png, prompt, c2w, fps)
    frames = int(c2w.shape[0])
    gpus = [g.strip() for g in s.gpus.split(",") if g.strip()]
    nproc = len(gpus)
    work = work_root / "cache"
    out = work_root / "outputs" / f"{s.backend}-{s.weights}-seed{seed}"
    logs = work_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_file = logs / f"{key}-{s.backend}-{s.weights}-seed{seed}-{time.strftime('%Y%m%d-%H%M%S')}.log"
    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in (s.extra_env or {}).items()})
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    env["PYTHONPATH"] = s.repo + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("PYTHONUNBUFFERED", "1")
    started = time.time()
    log(f"SparkStreamer case {key}: {frames} frames at {fps:g} fps on GPUs {','.join(gpus)} ({s.backend}, {s.weights})")
    if s.backend == "native":
        _run(_native_cmd(s, files, plan, dataset_root, work, out, nproc, frames, seed, "all"),
             cwd=s.repo, env=env, log=log, progress=progress, cancelled=cancelled, log_file=log_file)
        folder = out / DATASET
    else:
        _run(_native_cmd(s, files, plan, dataset_root, work, out / "prepare", nproc, frames, seed, "prepare"),
             cwd=s.repo, env=env, log=log, progress=None, cancelled=cancelled, log_file=log_file)
        venv = dict(env)
        if s.vllm_quant == "on":
            venv.setdefault("SPARKSTREAMER_QAT_PACK", "kernels")
        venv.setdefault("SPARKSTREAMER_VAE_TILING", "1")
        venv.setdefault("SPARKSTREAMER_VAE_TILES", "1")
        venv.setdefault("SPARKSTREAMER_VAE_TILES_PIPELINE", "1")
        venv.setdefault("SPARKSTREAMER_FAST_VAE_GRAPH", "0")
        _run(_vllm_cmd(s, files, plan, work, out, nproc, seed),
             cwd=s.repo, env=venv, log=log, progress=progress, cancelled=cancelled, log_file=log_file)
        folder = out
    av_mp4, mp4, wav = (folder / f"{key}{ext}" for ext in (".av.mp4", ".mp4", ".wav"))
    missing = [str(p) for p in (av_mp4, mp4, wav) if not p.is_file()]
    if missing:
        raise SparkStreamerError(f"finished without outputs {missing} (log: {log_file})")
    seconds = time.time() - started
    log(f"done in {seconds:.0f} s: {av_mp4}")
    return Result(key, str(av_mp4), str(mp4), str(wav), float(fps), frames, seconds, str(log_file))


def _cli() -> int:
    import io

    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import camera

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--package", required=True)
    ap.add_argument("--python", default="")
    ap.add_argument("--vllm-python", default="")
    ap.add_argument("--backend", default="native", choices=["native", "vllm"])
    ap.add_argument("--weights", default="live", choices=["live", "ema"])
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--work-root", default="")
    ap.add_argument("--vllm-quant", default="auto")
    ap.add_argument("--vllm-opt", default="off")
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--camera", default="push_in", help="preset name, or a .npy/.npz/.json trajectory")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--speed", type=float, default=1.5)
    ap.add_argument("--degrees-per-second", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    frames = camera.frame_count(a.seconds, a.fps)
    if a.camera in camera.PRESETS:
        c2w = camera.preset_trajectory(a.camera, frames, a.fps, a.speed, a.degrees_per_second)
    else:
        c2w = camera.resample(camera.load_trajectory(a.camera), frames)
    buffer = io.BytesIO()
    Image.open(a.image).convert("RGB").save(buffer, format="PNG")
    s = Settings(repo=a.repo, base=a.base, package=a.package, python=a.python, gpus=a.gpus,
                 backend=a.backend, vllm_python=a.vllm_python, weights=a.weights,
                 work_root=a.work_root, vllm_quant=a.vllm_quant, vllm_opt=a.vllm_opt)
    result = generate(s, buffer.getvalue(), a.prompt, c2w, fps=a.fps, seed=a.seed,
                      progress=lambda i, n: print(f"progress {i}/{n}", flush=True))
    print(json.dumps(result.__dict__, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
