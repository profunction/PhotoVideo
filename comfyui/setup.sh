#!/bin/bash
# 安装 ComfyUI + Manager + OpenPose 节点到 ~/PoseStudio。不需要管理员密码，不下载模型。
set -Eeuo pipefail
REF="${POSE_REF:-claude/intelligent-cannon-wrmukt}"
COMFY="cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733"   # ComfyUI 0.50.0
AUX="31f5a0558a8453ba1305d5fc10b4f75ed8f82b7c"     # comfyui_controlnet_aux
UV_VERSION="0.11.32"
H="$HOME/PoseStudio"
RAW="https://raw.githubusercontent.com/profunction/PhotoVideo/$REF/comfyui"
say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
die() { printf '\n\033[31m停止：%s\033[0m\n' "$*" >&2; exit 1; }
trap 'printf "\n\033[31m第 %s 行出错，安装没有完成。可以直接重新运行。\033[0m\n" "$LINENO" >&2' ERR

fetch() { # 仓库地址 目标文件夹 版本
  [ -d "$2/.git" ] || git clone --filter=blob:none "$1" "$2"
  git -C "$2" cat-file -e "$3^{commit}" 2>/dev/null || git -C "$2" fetch origin "$3"
  git -C "$2" -c advice.detachedHead=false checkout --quiet "$3"
}

main() {
  say "1/5 检查电脑"
  [ "$(uname -s)" = Darwin ] || die "这个脚本只能在 Mac 上运行。"
  [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ] || die "需要 Apple 芯片的 Mac。"
  [ "$(sw_vers -productVersion | cut -d. -f1)" -ge 14 ] || die "需要 macOS 14 或更新版本。"
  local free=$(( $(df -k "$HOME" | awk 'NR==2{print $4}') / 1000000 ))
  echo "硬盘剩余：约 ${free} GB"
  [ "$free" -ge 25 ] || die "空间不够。程序和模型一共要预留约 25 GB。"
  if ! xcode-select -p >/dev/null 2>&1; then
    xcode-select --install || true
    die "需要先装苹果的命令行工具（里面有 git）。请在弹出的窗口点“安装”，装完后重新运行这行命令。"
  fi

  mkdir -p "$H/bin"
  export UV_CACHE_DIR="$H/cache/uv" UV_PYTHON_INSTALL_DIR="$H/python" UV_PYTHON_PREFERENCE=only-managed
  unset VIRTUAL_ENV PYTHONPATH PYTHONHOME || true

  say "2/5 准备 Python 3.12 独立环境"
  if ! "$H/bin/uv" --version 2>/dev/null | grep -q " $UV_VERSION"; then
    curl -fL --retry 3 --progress-bar \
      "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz" |
      tar -xzf - -C "$H/bin" --strip-components 1
  fi
  [ -x "$H/venv/bin/python" ] || "$H/bin/uv" venv --seed --python 3.12 "$H/venv"

  say "3/5 下载 ComfyUI 和姿势节点"
  fetch https://github.com/comfyanonymous/ComfyUI "$H/ComfyUI" "$COMFY"
  fetch https://github.com/Fannovel16/comfyui_controlnet_aux "$H/ComfyUI/custom_nodes/comfyui_controlnet_aux" "$AUX"

  say "4/5 安装依赖（PyTorch、Manager 等，要几分钟）"
  "$H/bin/uv" pip install --python "$H/venv/bin/python" torch torchvision torchsde \
    -r "$H/ComfyUI/requirements.txt" -r "$H/ComfyUI/manager_requirements.txt" \
    -r "$H/ComfyUI/custom_nodes/comfyui_controlnet_aux/requirements.txt"
  "$H/venv/bin/python" -c 'import torch; ok = torch.backends.mps.is_available(); print("PyTorch", torch.__version__, "| GPU（MPS）可用：", ok); raise SystemExit(not ok)' ||
    die "PyTorch 没有找到 GPU。请把上面的文字发给我。"

  say "5/5 放好工作流和启动脚本"
  mkdir -p "$H/ComfyUI/user/default/workflows"
  local f
  for f in models.sh start.sh pose_reference.json; do
    curl -fsSL --retry 3 -o "$H/$f" "$RAW/$f"
  done
  chmod +x "$H/models.sh" "$H/start.sh"
  # 已经有同名工作流就不覆盖，免得冲掉你自己的修改
  [ -e "$H/ComfyUI/user/default/workflows/pose_reference.json" ] ||
    cp "$H/pose_reference.json" "$H/ComfyUI/user/default/workflows/"
  say "安装完成。下一步下载模型：~/PoseStudio/models.sh"
}
main "$@"
