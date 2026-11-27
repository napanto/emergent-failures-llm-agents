#!/bin/bash
# Restart llama-server with the flags of the main collection of E051 and wait until it answers.
# Restarting before every run empties the memory of the server (slot cache and prompt cache).
# Usage: server.sh LOG
# Environment: LLAMA_SERVER (path of the llama-server binary, build b11889),
#              WEIGHTS (path of Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf), PORT (default 8080).
set -u
LOG=${1:-server.log}
PORT=${PORT:-8080}
for p in $(pgrep -x llama-server); do kill -TERM "$p"; done
for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
for p in $(pgrep -x llama-server); do kill -KILL "$p"; done
for i in $(seq 1 30); do pgrep -x llama-server >/dev/null || break; sleep 1; done
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)
mkdir -p "$(dirname "$LOG")"
CUDA_VISIBLE_DEVICES=$UUID setsid nohup "$LLAMA_SERVER" -m "$WEIGHTS" --alias qwen3.6-35b-a3b-q4 \
  --host 127.0.0.1 --port "$PORT" \
  -ngl 999 -c 262144 --parallel 1 -fa on --reasoning-budget 0 --chat-template-kwargs '{"enable_thinking":false}' \
  --jinja -b 2048 -ub 512 --temp 0.7 --top-k 20 --top-p 0.8 --min-p 0 --presence-penalty 1.5 \
  --metrics --no-webui >> "$LOG" 2>&1 < /dev/null &
for i in $(seq 1 450); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && echo SERVER-UP || { echo SERVER-DOWN; exit 1; }
