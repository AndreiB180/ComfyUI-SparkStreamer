# ComfyUI-SparkStreamer

这是 [SparkStreamer](https://github.com/AlibabaResearch/SparkDiffusion) 的 ComfyUI 节点。SparkStreamer
是 MiniMax-H3 33B 的流式音视频版本：给它一张首帧图、一段文字描述和一条相机轨迹，它生成一段
1344x768、24 fps 的视频，带立体声。

这些节点没有另写一套推理。它们把你的输入存成 SparkDiffusion 仓库要的格式，再调用仓库自己的推理
（原生或 vLLM-Omni），用的是发布的权重
[alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8)。

[English](README.md)

## 节点

| 节点 | 作用 |
|---|---|
| SparkStreamer Model | 填各样东西放在哪（代码、转换好的底座、发布权重、Python 环境），用哪几张卡、哪个后端、哪份权重 |
| SparkStreamer Camera (Preset) | 13 种运镜：静止、推、拉、横移、升降、摇、俯仰、环绕；可以设时长、速度和缓动 |
| SparkStreamer Camera (Combine) | 两种运镜同时做，比如边推边往左摇 |
| SparkStreamer Camera (From File) | 读你自己的相机轨迹：`.npy`、`.npz` 或 `.json`，`c2w` 或 `w2c` 矩阵都行 |
| SparkStreamer Generate | 输入图、描述、相机和种子；输出逐帧画面（IMAGE）、声音（AUDIO）、`.av.mp4` 的路径和帧率，新版 ComfyUI 还多一个 VIDEO |

`.av.mp4` 里已经带着声音，可以直接用 `video_path` 或 `video`，也可以把 `frames` 和 `audio` 接到任何
存视频的节点上。Generate 节点上也能直接预览。

`example_workflows/sparkstreamer_image_to_video.json` 是一个现成的流程：读图、Model 节点、边推边左摇、
生成。拖进 ComfyUI，填好路径、选一张图就能跑。

## 需要准备什么

模型有 33B 参数，这次发布没有单卡版本，所以要一台多卡机器。比如原生后端用 8 张 80 GB 的
A100/H100/H200，vLLM-Omni 后端用 4 张 H100/H200。ComfyUI 要装在同一台机器上。

1. **SparkDiffusion 代码**：克隆 `https://github.com/AlibabaResearch/SparkDiffusion`，按它的
   `docs/environments/README.md` 装好 SparkStreamer 环境（`requirements-sparkstreamer.txt` 加 FlashAttention）。
   要用 vLLM-Omni 后端，还要用 `scripts/sparkstreamer/install_serving.sh` 装好部署环境。
2. **底座模型**：下载 [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)，用
   `scripts/sparkstreamer/convert_h3_training_weights.py` 转换（见 `docs/training.md` 的
   "Environment and base weights" 一节）。
3. **发布权重**：`hf download alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8 --local-dir <目录>`。
   Hugging Face 上所有文件都放在根目录，节点认这种放法，也认以前文档里写的 `support/` 加子目录的放法。
4. **本插件**：在 ComfyUI-Manager 里搜 `SparkStreamer` 安装（[节点商店页面](https://registry.comfy.org/nodes/sparkstreamer)），或者克隆仓库：

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/AndreiB180/ComfyUI-SparkStreamer
   ```

   只用到 `numpy`、`Pillow` 和 `av`，ComfyUI 都自带。

路径可以在 Model 节点里填，也可以在启动 ComfyUI 之前设成环境变量，设一次就行：`SPARKSTREAMER_REPO`、
`SPARKSTREAMER_BASE`、`SPARKSTREAMER_PACKAGE`、`SPARKSTREAMER_PYTHON`、`SPARKSTREAMER_VLLM_PYTHON`、
`SPARKSTREAMER_GPUS`、`SPARKSTREAMER_WORK_ROOT`。

## 点运行以后发生了什么

1. Generate 把图、描述和相机存进 `<work_root>/inputs/<key>/`，再给它们写一条计划（`input_kind: demo`）。
   key 是输入内容的哈希，所以同样的输入总是落在同一个文件夹。
2. 用 `native` 后端时，它用 `sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-sgfplus-source-length-sp8.yaml`
   跑一次 `python -m sparkstreamer infer`，每张卡一个进程，做序列并行。用 `vllm` 后端时，先用同一条命令
   只做 prepare 这一步，把描述、图和相机编码好，再用 `scripts/sparkstreamer/vllm_infer.py` 在这几张卡上
   做张量并行生成。
3. 结果在 `<work_root>/outputs/<后端>-<权重>-seed<种子>/`，每次运行的完整日志在 `<work_root>/logs/`。
   编码好的输入会缓存，同样的输入换个种子，就不用再编码文字和图片。

每次运行都要重新加载模型。第一次要几分钟，模型文件进了系统的文件缓存以后会快一些。在 ComfyUI 里取消，
会停掉它启动的所有进程。

### 80 GB 的显卡

SparkDiffusion 在 [#37](https://github.com/AlibabaResearch/SparkDiffusion/pull/37)（2026-12-05 合入）之前的版本，在 80 GB 的显卡上一开始生成就会
显存不够，报 `NCCL Error 1: unhandled cuda error`。原因是每张卡先把整个底座（约 66 GB）加载进来，
再切分到各张卡上；切完以后，PyTorch 把空出来的显存留在自己的缓存里，没有还给显卡。#37 修好了这个
问题。为了让旧版本也能跑，节点通过 `sparkstreamer_native.py` 启动原生推理：照原样运行
`python -m sparkstreamer`，只在切分之后多调一次 `torch.cuda.empty_cache()`，在新版本上这一步没有影响。

vLLM 后端的 `vllm_quant: on` 要显卡支持 FP8（SM89 及以上）。A100 上请保持 `auto`。

## 相机轨迹

相机轨迹是每帧一个相机到世界的矩阵（`c2w`），用 OpenCV 坐标（x 向右、y 向下、z 向前），以第一帧为准。
模型每秒生成 24 帧，所以 5 秒的片子要 121 个矩阵。距离沿用训练数据的单位，走路、推轨这类镜头大约每秒
移动 1 到 4 个单位。片子至少 22 帧；超过 960 帧时会自动改用流式解码。

## 不开 ComfyUI

`runner.py` 在命令行里做同样的事，适合先检查环境有没有装好：

```bash
python runner.py --repo /path/SparkDiffusion --base /path/MiniMax-H3-converted \
  --package /path/SparkStreamer-H3-33B-158F-4Step-FP8 --python /path/env/bin/python \
  --image first.png --prompt "..." --camera push_in --seconds 5 --gpus 0,1,2,3,4,5,6,7
```

## 在哪测过

2026-12-05，一台 8 张 A100-SXM4 80 GB 的机器。原生后端（8 卡序列并行）生成 5 秒的片子，连加载模型
约 3 分钟。vLLM-Omni 后端（4 卡张量并行，`vllm_quant: auto`）也跑通了。版本：ComfyUI 0.47.0（46cae1d），
SparkDiffusion b0bd9d0，发布权重 26879c7 版。

## 许可

节点代码用 Apache-2.0。模型权重适用 MiniMax H3 Community License（见模型页面）。本插件不包含、也不会下载权重。
