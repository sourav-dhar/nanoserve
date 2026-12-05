# Records docs/media/stream.gif: nanoserve streaming a chat reply from the real Qwen3-0.6B.
#
#   make demo        (or: vhs docs/media/tapes/stream.tape, from the repository root)
#
# Needs vhs, ffmpeg and ttyd, the weights in ./models/Qwen__Qwen3-0.6B (see the README), and an
# Apple-silicon Mac: the server picks MPS by itself. It needs no secret. The hidden parts start the
# server on port 8765, wait for /health (the recording fails if it never answers, if the server
# dies, or if something already answers on the port), send one short request to warm the engine
# up, and stop the server at the end. The visible part is one command and its real output. The
# recording shows no timing and no throughput figure.

Output docs/media/stream.gif

Set Shell "bash"
Set FontFamily "Menlo"
Set FontSize 18
Set Width 1200
Set Height 600
Set Padding 20
Set Theme "Catppuccin Mocha"
Set Framerate 25
Set TypingSpeed 4ms

# Hidden setup. The marker words are split with '' in the typed text, so a Wait matches the
# command's output and not the line that was typed. The log is a mktemp file; the shell's EXIT
# trap stops the server and removes it, so the teardown runs even when a Wait times out. A server
# that already answers on the port (a stale one) fails the recording at once and is never touched
# (SRV stays empty, so the trap kills nothing); a server that dies while starting fails it in
# seconds, not after the whole wait.
Hide
Type "export PS1='$ ' BASH_SILENCE_DEPRECATION_WARNING=1" Enter
Type "SRV=; LOG=$(mktemp); trap 'kill $SRV 2>/dev/null; rm -f $LOG' EXIT" Enter
Type "if curl -s --max-time 2 http://127.0.0.1:8765/health >/dev/null; then echo PORT_BU''SY; else MODEL_ID=./models/Qwen__Qwen3-0.6B uv run python examples/serve.py --port 8765 >$LOG 2>&1 & SRV=$!; fi" Enter
Type `for i in $(seq 120); do [ -n "$SRV" ] || break; curl -sf http://127.0.0.1:8765/health >/dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 1; done` Enter
Type `if [ -n "$SRV" ] && kill -0 $SRV 2>/dev/null && curl -sf http://127.0.0.1:8765/health >/dev/null; then echo SERVER_RE''ADY; else echo SERVER_FA''ILED; fi` Enter
# Any of the three markers ends the first Wait; only SERVER_READY passes the second, which fails
# the recording in two seconds when the first one saw a failure.
Wait+Screen@150s /SERVER_READY|SERVER_FAILED|PORT_BUSY/
Wait+Screen@2s /SERVER_READY/
Type "clear" Enter
# Warm-up: the same kind of request as the visible one, so the visible one is not the first ever.
Type "uv run python examples/stream_client.py --base-url http://127.0.0.1:8765 --chat --no-thinking --prompt Hi --max-tokens 8 >/dev/null 2>&1 && echo WARM_D''ONE" Enter
Wait+Screen@120s /WARM_DONE/
Type "clear" Enter
Show

Set TypingSpeed 40ms
Sleep 1s
Type `uv run python examples/stream_client.py --base-url http://127.0.0.1:8765 \` Enter
Type `  --chat --no-thinking --max-tokens 96 \` Enter
Type `  --prompt "Explain in two sentences what a KV cache is."` Enter

# The usage line is the last thing the client prints.
Wait+Screen@120s /total_tokens=[0-9]+/
Sleep 4s

Hide
Type "kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; rm -f $LOG; sleep 1" Enter
Sleep 2s
