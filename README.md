# ComfyUI-SparkStreamer

ComfyUI nodes for [SparkStreamer](https://github.com/AlibabaResearch/SparkDiffusion), the
streaming audio-video version of MiniMax-H3 33B. You give it a first frame, a text prompt and a
camera path, and it returns a 1344x768, 24 fps video with stereo sound.

The nodes do not reimplement the model. They save your inputs in the format the SparkDiffusion
repository expects, then run the repository's own inference (native or vLLM-Omni) with the
released weights,
[alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8).

[中文说明](README_zh.md)

## Nodes

| Node | What it does |
|---|---|
| SparkStreamer Model | Where things are (code, converted base model, released weights, Python environments), which GPUs, which backend, which weights |
| SparkStreamer Camera (Preset) | 13 camera moves: static, push in, pull out, truck, crane, pan, tilt, orbit; with length, speed and easing |
| SparkStreamer Camera (Combine) | Two moves at once, for example push in while panning left |
| SparkStreamer Camera (From File) | Your own camera path from `.npy`, `.npz` or `.json`, as `c2w` or `w2c` matrices |
| SparkStreamer Generate | Image + prompt + camera + seed in; frames (IMAGE), sound (AUDIO), the path of the `.av.mp4`, the fps, and VIDEO on recent ComfyUI out |

The `.av.mp4` already has the sound in it, so you can use `video_path` or `video` directly, or
connect `frames` and `audio` to any node that saves video. The Generate node also shows the clip
as a preview.

`example_workflows/sparkstreamer_image_to_video.json` is a ready-made graph: Load Image, the
Model node, push in plus pan left, and Generate. Drag it into ComfyUI, fill in the paths and pick
an image.

## What you need

The model has 33B parameters and this release has no single-GPU version, so you need one machine
with several large GPUs, for example 8x 80 GB A100/H100/H200 for the native backend or
4x H100/H200 for vLLM-Omni. ComfyUI must run on the same machine.

1. **SparkDiffusion code**: clone `https://github.com/AlibabaResearch/SparkDiffusion` and set up
   the SparkStreamer environment as described in its `docs/environments/README.md`
   (`requirements-sparkstreamer.txt` plus FlashAttention). For the vLLM-Omni backend, also set up
   the serving environment with `scripts/sparkstreamer/install_serving.sh`.
2. **Base model**: download [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
   and convert it with `scripts/sparkstreamer/convert_h3_training_weights.py` (see "Environment
   and base weights" in `docs/training.md`).
3. **Released weights**: `hf download alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8 --local-dir <folder>`.
   The nodes accept the flat layout used on Hugging Face as well as the older nested layout
   (`support/` plus a checkpoint folder).
4. **These nodes**: in ComfyUI-Manager, search for `SparkStreamer`
   ([Comfy Registry page](https://registry.comfy.org/nodes/sparkstreamer)), or clone the repository:

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/AndreiB180/ComfyUI-SparkStreamer
   ```

   They only use `numpy`, `Pillow` and `av`, which come with ComfyUI.

You can type the paths into the Model node, or set them once as environment variables before
starting ComfyUI: `SPARKSTREAMER_REPO`, `SPARKSTREAMER_BASE`, `SPARKSTREAMER_PACKAGE`,
`SPARKSTREAMER_PYTHON`, `SPARKSTREAMER_VLLM_PYTHON`, `SPARKSTREAMER_GPUS`,
`SPARKSTREAMER_WORK_ROOT`.

## What happens when you run it

1. Generate saves the image, prompt and camera in `<work_root>/inputs/<key>/` and writes a
   one-line plan for them (`input_kind: demo`). The key is a hash of the inputs, so the same
   inputs always land in the same folder.
2. With the `native` backend it runs `python -m sparkstreamer infer` once, with
   `sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-sgfplus-source-length-sp8.yaml` and one
   sequence-parallel process per GPU. With `vllm` it runs the same command only for the prepare
   step, which encodes the prompt, image and camera, and then generates with
   `scripts/sparkstreamer/vllm_infer.py`, tensor-parallel across the GPUs.
3. Results go to `<work_root>/outputs/<backend>-<weights>-seed<seed>/` and the full log of each
   run to `<work_root>/logs/`. The encoded inputs are cached, so trying another seed on the same
   inputs skips the text and image encoding.

Every run loads the model from scratch. That takes several minutes the first time and less once
the files are in the operating system's file cache. Cancelling the run in ComfyUI stops the
processes it started.

### 80 GB GPUs

SparkDiffusion checkouts from before [#37](https://github.com/AlibabaResearch/SparkDiffusion/pull/37) (merged on 2026-12-05) run out of GPU memory
on 80 GB GPUs when generation starts, with `NCCL Error 1: unhandled cuda error`. Each GPU first
loads the whole base model (about 66 GB), and after the model is split across the GPUs PyTorch
kept the freed memory in its cache instead of giving it back; #37 gives it back. So that older
checkouts work too, the nodes start native inference through `sparkstreamer_native.py`. It runs
`python -m sparkstreamer` unchanged and adds the same `torch.cuda.empty_cache()` after the split,
which changes nothing on newer checkouts.

For the vLLM backend, `vllm_quant: on` needs GPUs with FP8 support (SM89 or newer). On A100 keep
it at `auto`.

## Camera paths

A camera path is one camera-to-world (`c2w`) matrix per frame, in OpenCV axes (x right, y down,
z forward), relative to the first frame. The model makes 24 frames per second, so a 5-second clip
needs 121 matrices. Distances are in the units of the training data, where walking or dolly
shots move about 1 to 4 units per second. A clip needs at least 22 frames; past 960 frames the
video is decoded in streaming mode automatically.

## Without ComfyUI

`runner.py` does the same thing from the command line, which is handy for checking your setup
first:

```bash
python runner.py --repo /path/SparkDiffusion --base /path/MiniMax-H3-converted \
  --package /path/SparkStreamer-H3-33B-158F-4Step-FP8 --python /path/env/bin/python \
  --image first.png --prompt "..." --camera push_in --seconds 5 --gpus 0,1,2,3,4,5,6,7
```

## Tested on

One machine with 8x A100-SXM4 80 GB, on 2026-12-05. The native backend (8 GPUs, sequence
parallel) made a 5-second clip in about 3 minutes, model loading included. The vLLM-Omni backend
(4 GPUs, tensor parallel, `vllm_quant: auto`) worked as well. Versions: ComfyUI 0.47.0 (46cae1d),
SparkDiffusion b0bd9d0, released weights at revision 26879c7.

## License

The node code is Apache-2.0. The model weights are under the MiniMax H3 Community License (see
the model page). These nodes neither include nor download them.
