#!/bin/bash
# 下载 SDXL 和 OpenPose ControlNet。先显示大小和许可证，输入 y 才开始；中断后再运行会接着下。
set -euo pipefail
M="$HOME/PoseStudio/ComfyUI/models"
PY="$HOME/PoseStudio/venv/bin/python"
cat <<'T'
将下载两个模型，合计约 9.5 GB：
1. SDXL 1.0 基础模型，约 6.9 GB
   许可证：https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0
2. OpenPose ControlNet（xinsir），约 2.5 GB
   许可证：https://huggingface.co/xinsir/controlnet-openpose-sdxl-1.0
第一次提取骨架时，插件还会自动下载几百 MB 的姿势识别模型（lllyasviel/Annotators）。
T
printf '看过许可证并同意，开始下载？(y/N) '
read -r a </dev/tty
[ "$a" = y ] || [ "$a" = Y ] || { echo "已取消，没有下载。"; exit 0; }

get() { # 网址 保存位置
  if [ -s "$2" ]; then echo "已有：$2"; return; fi
  echo "下载到：$2"
  curl -fL -C - --retry 5 -o "$2.part" "$1"
  "$PY" - "$2.part" <<'P' || { echo "文件不完整或已损坏：$2.part。请重新运行；还是不行就把这个文件移走再下。" >&2; exit 1; }
import os, struct, sys, json
p = sys.argv[1]
with open(p, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    assert n < 100_000_000
    end = max(v["data_offsets"][1] for k, v in json.loads(f.read(n)).items() if k != "__metadata__")
assert os.path.getsize(p) == 8 + n + end
P
  mv "$2.part" "$2"
}
get https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors \
  "$M/checkpoints/sd_xl_base_1.0.safetensors"
get https://huggingface.co/xinsir/controlnet-openpose-sdxl-1.0/resolve/main/diffusion_pytorch_model.safetensors \
  "$M/controlnet/openpose-sdxl-xinsir.safetensors"
echo; echo "模型已就绪："; ls -lh "$M/checkpoints/sd_xl_base_1.0.safetensors" "$M/controlnet/openpose-sdxl-xinsir.safetensors"
echo "启动：~/PoseStudio/start.sh"
