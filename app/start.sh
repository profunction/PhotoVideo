#!/bin/bash
# 启动后台服务（已在运行则直接用），等它就绪后输出网址。
export AISTUDIO_HOME="${AISTUDIO_HOME:-$HOME/AIStudio}" AISTUDIO_PORT="${AISTUDIO_PORT:-17861}"
export LANG=en_US.UTF-8 PYTHONUTF8=1
URL="http://127.0.0.1:$AISTUDIO_PORT"
up() { curl -s --noproxy '*' -m 2 "$URL/api/health" 2>/dev/null | grep -q '"aistudio"'; }
if ! up; then
  mkdir -p "$AISTUDIO_HOME/logs"
  nohup "$AISTUDIO_HOME/app-env/bin/python" "$AISTUDIO_HOME/app/server.py" \
    >>"$AISTUDIO_HOME/logs/server.log" 2>&1 </dev/null &
  for _ in $(seq 60); do up && break; sleep 0.25; done
fi
if up; then echo "$URL"; else
  echo "AI Studio 启动失败，请查看 $AISTUDIO_HOME/logs/server.log" >&2; exit 1
fi
