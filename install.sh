#!/bin/bash
# AI Studio 安装 / 更新脚本。不需要管理员密码，不下载模型，不删除任何文件。
set -Eeuo pipefail  # -E：函数里出错也会显示下面的提示

REF="${AISTUDIO_REF:-claude/intelligent-cannon-wrmukt}"
MFLUX_VERSION="0.25.0"
LTX_COMMIT="09df30a36c42d67145067b93da53b24e5faf270c"   # ltx-2-mlx 0.19.1
COMFY_COMMIT="cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733"  # ComfyUI 0.50.0
AUX_COMMIT="31f5a0558a8453ba1305d5fc10b4f75ed8f82b7c"    # comfyui_controlnet_aux
UV_VERSION="0.11.32"
H="$HOME/AIStudio"

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
die()  { printf '\n\033[31m停止：%s\033[0m\n' "$*" >&2; exit 1; }
trap 'printf "\n\033[31m安装没有完成（第 %s 行出错）。把上面的文字复制发给 Claude；修好后可以重新运行，不会重复下载。\033[0m\n" "$LINENO" >&2' ERR

main() {
  say "1/7 检查电脑"
  [ "$(uname -s)" = Darwin ] || die "这个脚本只能在 Mac 上运行。"
  [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ] || die "需要 Apple 芯片（M 系列）的 Mac。"
  local os mem free
  os="$(sw_vers -productVersion)"
  mem=$(( $(sysctl -n hw.memsize) / 1073741824 ))
  free=$(( $(df -k "$HOME" | awk 'NR==2{print $4}') / 1000000 ))
  echo "macOS：$os"
  echo "芯片：$(sysctl -n machdep.cpu.brand_string)"
  echo "内存：${mem} GB"
  echo "硬盘剩余：约 ${free} GB"
  [ "${os%%.*}" -ge 14 ] || die "需要 macOS 14 或更新版本，请先在“系统设置 > 通用 > 软件更新”里升级。"
  [ "$mem" -ge 16 ] || die "内存少于 16 GB，跑不动这些模型。"
  [ "$free" -ge 20 ] || die "空间不够。光安装程序就要预留 20 GB，模型还要另外的空间。请先清理。"

  mkdir -p "$H/bin" "$H/cache" "$H/logs" "$H/outputs"
  [ -x "$H/app/stop.sh" ] && "$H/app/stop.sh"
  export UV_CACHE_DIR="$H/cache/uv" UV_PYTHON_INSTALL_DIR="$H/python" UV_PYTHON_PREFERENCE=only-managed
  export UV_TOOL_DIR="$H/photo-env" UV_TOOL_BIN_DIR="$H/bin" UV_NO_MODIFY_PATH=1
  unset VIRTUAL_ENV PYTHONPATH PYTHONHOME || true
  export PATH="$H/bin:$PATH"
  TMP="$(mktemp -d "$H/cache/install.XXXXXX")"

  say "2/7 准备 Python 工具（uv）"
  if ! "$H/bin/uv" --version 2>/dev/null | grep -q " $UV_VERSION"; then
    curl -fL --retry 3 --progress-bar -o "$TMP/uv.tgz" \
      "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz"
    tar -xzf "$TMP/uv.tgz" -C "$H/bin" --strip-components 1
  fi
  "$H/bin/uv" --version

  say "3/7 安装 App 界面"
  local here src
  here="$(cd "$(dirname "${BASH_SOURCE[0]:-/nonexistent}")" 2>/dev/null && pwd || true)"
  if [ -n "$here" ] && [ -f "$here/app/server.py" ]; then
    src="$here"
  else
    curl -fL --retry 3 --progress-bar -o "$TMP/app.tgz" "https://codeload.github.com/profunction/PhotoVideo/tar.gz/$REF"
    mkdir "$TMP/src"; tar -xzf "$TMP/app.tgz" -C "$TMP/src" --strip-components 1
    src="$TMP/src"
  fi
  mkdir -p "$H/app"; cp -R "$src/app/." "$H/app/"
  [ -x "$H/app-env/bin/python" ] || uv venv --quiet --python 3.12 "$H/app-env"
  uv pip install --quiet --python "$H/app-env/bin/python" imageio-ffmpeg==0.8.2
  ln -sf "$("$H/app-env/bin/python" -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')" "$H/bin/ffmpeg"
  "$H/bin/ffmpeg" -version | sed -n 1p

  say "4/7 安装照片功能（mflux ${MFLUX_VERSION}，独立环境）"
  uv tool install --python 3.12 --force "mflux==$MFLUX_VERSION"
  "$H/photo-env/mflux/bin/mflux-generate-z-image-turbo" --help >/dev/null
  "$H/photo-env/mflux/bin/mflux-generate-flux2-edit" --help >/dev/null
  echo "照片程序正常。"

  say "5/7 安装视频功能（ltx-2-mlx，独立环境）"
  if install_video; then echo "视频程序正常。"; else
    printf '\033[31m视频功能没有装好，照片功能不受影响。请把上面的文字发给 Claude。\033[0m\n'
  fi

  say "6/7 安装姿势研习（ComfyUI，独立环境）"
  if install_pose; then echo "姿势研习程序正常，可以使用 GPU。"; else
    printf '\033[31m姿势研习没有装好，其他功能不受影响。请把上面的文字发给 Claude。\033[0m\n'
  fi

  say "7/7 放到“应用程序”"
  local apps=/Applications
  [ -w "$apps" ] || { apps="$HOME/Applications"; mkdir -p "$apps"; }
  if [ -e "$apps/AI Studio.app" ] && ! grep -qxF "$apps/AI Studio.app" "$H/.installed-app" 2>/dev/null; then
    die "$apps 里已经有一个别的“AI Studio.app”，我不会覆盖它。请先给它改名，再重新运行。"
  fi
  osacompile -s -o "$apps/AI Studio.app" "$H/app/launcher.applescript"
  echo "$apps/AI Studio.app" >"$H/.installed-app"

  say "安装完成"
  echo "位置：$apps/AI Studio.app"
  echo "正在打开。第一次使用时，界面会列出模型大小和许可证，你同意后才会下载。"
  open "$apps/AI Studio.app"
}

install_video() (
  set -e
  dir="$H/ltx-2-mlx-${LTX_COMMIT:0:8}"
  if [ ! -f "$dir/pyproject.toml" ]; then
    curl -fL --retry 3 --progress-bar -o "$TMP/ltx.tgz" "https://codeload.github.com/dgrauet/ltx-2-mlx/tar.gz/$LTX_COMMIT" || exit 1
    mkdir -p "$dir"; tar -xzf "$TMP/ltx.tgz" -C "$dir" --strip-components 1 || exit 1
  fi
  cd "$dir" || exit 1
  uv sync --python 3.12 --frozen --all-extras || exit 1
  .venv/bin/ltx-2-mlx generate --help >/dev/null || exit 1
  ln -sfn "$dir" "$H/video"
)

# 这里不装 ComfyUI-Manager：它需要联网，而 App 生成时强制离线。
install_pose() (
  dir="$H/ComfyUI-${COMFY_COMMIT:0:8}"
  aux="$dir/custom_nodes/comfyui_controlnet_aux"
  if [ ! -f "$aux/requirements.txt" ]; then
    curl -fL --retry 3 --progress-bar -o "$TMP/comfy.tgz" "https://codeload.github.com/comfyanonymous/ComfyUI/tar.gz/$COMFY_COMMIT" || exit 1
    curl -fL --retry 3 --progress-bar -o "$TMP/aux.tgz" "https://codeload.github.com/Fannovel16/comfyui_controlnet_aux/tar.gz/$AUX_COMMIT" || exit 1
    mkdir -p "$aux"
    tar -xzf "$TMP/comfy.tgz" -C "$dir" --strip-components 1 || exit 1
    tar -xzf "$TMP/aux.tgz" -C "$aux" --strip-components 1 || exit 1
  fi
  [ -x "$H/pose-env/bin/python" ] || uv venv --quiet --python 3.12 "$H/pose-env" || exit 1
  uv pip install --python "$H/pose-env/bin/python" torch torchvision torchsde \
    -r "$dir/requirements.txt" -r "$aux/requirements.txt" || exit 1
  "$H/pose-env/bin/python" -c 'import torch; ok = torch.backends.mps.is_available(); print("PyTorch", torch.__version__, "| GPU（MPS）可用：", ok); raise SystemExit(not ok)' || exit 1
  ln -sfn "$dir" "$H/ComfyUI"
)

main "$@"
