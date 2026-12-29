#!/bin/bash
# 停止后台服务以及正在运行的任务。先确认端口上的确实是 AI Studio。
H="${AISTUDIO_HOME:-$HOME/AIStudio}"; URL="http://127.0.0.1:${AISTUDIO_PORT:-17861}"
up() { curl -s --noproxy '*' -m 2 "$URL/api/health" 2>/dev/null | grep -q '"aistudio"'; }
up || exit 0
curl -s --noproxy '*' -m 5 -X POST -d '{}' "$URL/api/quit" >/dev/null
for _ in $(seq 40); do up || exit 0; sleep 0.25; done
echo "AI Studio 没有正常退出，请查看 $H/logs/server.log" >&2; exit 1
