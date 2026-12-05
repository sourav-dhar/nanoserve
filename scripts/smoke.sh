#!/usr/bin/env bash
# End-to-end smoke test: stamp the environment, get the model, generate offline, start the
# server, and check every endpoint with curl. Exits non-zero at the first failed check and
# prints SMOKE OK only when all of them passed.
#
#   make smoke        # the real model (Qwen/Qwen3-0.6B, or MODEL_ID) on this machine's device
#   make smoke-tiny   # a tiny random checkpoint on CPU: no network, no weights, seconds
#
# Environment:
#   PYTHON          the interpreter that runs the Python steps (default: python; `make` runs
#                   this script under `uv run`, which puts the project's Python on PATH)
#   MODEL_ID        a Hugging Face id (downloaded into ./models) or an existing directory,
#                   which skips the download (default: Qwen/Qwen3-0.6B)
#   HOST, PORT      where the server listens (default: 127.0.0.1:8000)
#   SMOKE_TINY=1    write a tiny checkpoint into a temp dir, serve that on CPU
#   SMOKE_SERVER_CMD  the command that starts the server (the tests replace it)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-python}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-0.6B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
SMOKE_TINY="${SMOKE_TINY:-0}"
BASE="http://$HOST:$PORT"
TOTAL=7
HEALTH_SECONDS=120

WORK="$(mktemp -d)"
LOG="$WORK/server.log"
SERVER_PID=""

# Kill a process and every descendant of it (the server command may be a shell that started
# the real server), leaves first.
kill_tree() {
  local pid="$1" child
  for child in $(pgrep -P "$pid" 2>/dev/null || true); do
    kill_tree "$child"
  done
  kill "$pid" 2>/dev/null || true
}

cleanup() {
  if [ -n "$SERVER_PID" ]; then
    kill_tree "$SERVER_PID"
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT

step() { echo; echo "== $1/$TOTAL $2 =="; }

fail() {
  echo "SMOKE FAILED: $*" >&2
  exit 1
}

show_log_tail() {
  echo "--- last lines of the server log ($LOG) ---" >&2
  tail -n 40 "$LOG" >&2 || true
  echo "--- end of the server log ---" >&2
}

# Fetch a URL into a file; the HTTP status goes to stdout.
fetch() {
  local out="$1"
  shift
  curl -sS --max-time 120 -o "$out" -w '%{http_code}' "$@"
}

# Run scripts/smoke_check.py; its message says which check failed.
check() {
  "$PYTHON" scripts/smoke_check.py "$@" || fail "check '$1' failed (see above)"
}

command -v "$PYTHON" >/dev/null 2>&1 \
  || fail "PYTHON='$PYTHON' is not an executable; set PYTHON, or run 'make smoke' (uv run puts Python on PATH)"
command -v curl >/dev/null 2>&1 || fail "curl is not installed"

step 1 "environment stamp"
"$PYTHON" scripts/env_report.py || echo "(env_report failed; continuing)"

step 2 "model"
if [ "$SMOKE_TINY" = "1" ]; then
  MODEL_ID="$WORK/tiny-model"
  export NANOSERVE_DEVICE=cpu
  "$PYTHON" scripts/make_tiny_checkpoint.py "$MODEL_ID" || fail "could not write the tiny checkpoint"
  echo "tiny checkpoint at $MODEL_ID, device cpu"
elif [ -d "$MODEL_ID" ]; then
  echo "using the local directory $MODEL_ID (no download)"
else
  case "$MODEL_ID" in
    /* | ./* | ../* | ~*)
      fail "model directory '$MODEL_ID' does not exist; download it first with: $PYTHON scripts/download_model.py --model Qwen/Qwen3-0.6B"
      ;;
  esac
  "$PYTHON" scripts/download_model.py --model "$MODEL_ID" || fail "could not download '$MODEL_ID'"
fi
export MODEL_ID

step 3 "offline generation"
"$PYTHON" examples/offline_generate.py --model "$MODEL_ID" --max-tokens 16 \
  || fail "offline generation failed"

step 4 "start the server and wait for /health"
if curl -s --max-time 2 -o /dev/null "$BASE/health"; then
  fail "something already answers on $BASE; free the port or set PORT"
fi
if [ -z "${SMOKE_SERVER_CMD:-}" ]; then
  SMOKE_SERVER_CMD="$(printf '%q' "$PYTHON") examples/serve.py --model $(printf '%q' "$MODEL_ID") --host $HOST --port $PORT"
fi
echo "server command: $SMOKE_SERVER_CMD"
bash -c "$SMOKE_SERVER_CMD" >"$LOG" 2>&1 &
SERVER_PID=$!

waited=0
until curl -sf --max-time 2 -o /dev/null "$BASE/health"; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    show_log_tail
    fail "server exited before /health answered"
  fi
  if [ "$waited" -ge $((HEALTH_SECONDS * 2)) ]; then
    show_log_tail
    fail "/health did not answer within ${HEALTH_SECONDS}s"
  fi
  sleep 0.5
  waited=$((waited + 1))
done
echo "server healthy after about $((waited / 2))s"

step 5 "models, completion and chat"
status="$(fetch "$WORK/models.json" "$BASE/v1/models")" || fail "GET /v1/models: curl failed"
[ "$status" = "200" ] || fail "GET /v1/models answered HTTP $status"
check models "$WORK/models.json" --served "$MODEL_ID"

status="$(fetch "$WORK/completion.json" "$BASE/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}')" \
  || fail "POST /v1/completions: curl failed"
[ "$status" = "200" ] || fail "POST /v1/completions answered HTTP $status: $(head -c 300 "$WORK/completion.json")"
check completion "$WORK/completion.json"

status="$(fetch "$WORK/chat.json" "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Say hello in five words."}], "max_tokens": 16, "temperature": 0}')" \
  || fail "POST /v1/chat/completions: curl failed"
[ "$status" = "200" ] || fail "POST /v1/chat/completions answered HTTP $status: $(head -c 300 "$WORK/chat.json")"
check chat "$WORK/chat.json"

step 6 "streaming"
status="$(fetch "$WORK/stream.txt" -N "$BASE/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0, "stream": true, "stream_options": {"include_usage": true}}')" \
  || fail "POST /v1/completions (stream): curl failed"
[ "$status" = "200" ] || fail "streaming completion answered HTTP $status: $(head -c 300 "$WORK/stream.txt")"
check stream "$WORK/stream.txt"
"$PYTHON" examples/stream_client.py --base-url "$BASE" \
  --prompt "In one sentence, what does a serving engine do?" --max-tokens 16 \
  || fail "examples/stream_client.py exited non-zero"

step 7 "oversize request"
status="$(fetch "$WORK/oversize.json" "$BASE/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "hello", "max_tokens": 100000000}')" \
  || fail "POST /v1/completions (oversize): curl failed"
check oversize "$status" "$WORK/oversize.json"

echo
echo "SMOKE OK"
