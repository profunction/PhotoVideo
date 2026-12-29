#!/bin/bash
# 启动 ComfyUI 并打开浏览器。按 Control + C 停止。
# --offline：不载入付费云端节点，界面不连外网。
cd "$HOME/PoseStudio/ComfyUI" || exit 1
export PYTORCH_ENABLE_MPS_FALLBACK=1 PATH="$HOME/PoseStudio/bin:$PATH"
exec "$HOME/PoseStudio/venv/bin/python" main.py --enable-manager --offline --auto-launch "$@"
