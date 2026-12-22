#!/usr/bin/env bash
# Prefill parity curve for the HRX port against stock, same box, same window, same
# request sequence. The two arms differ only in the library: the HRX arm preloads
# the campaign lib, the stock arm uses /opt/rocm.
#
# Why a curve and not one shape: stock prefill t/s scales hard with prompt size
# (9.49: median 143 t/s under 1k tokens, 495-586 at 3k-6k, 1074-1203 at 6k-12k,
# 1235-1478 above 32k), so a single prompt length compares nothing. These sizes
# straddle those bucket edges.
#
# Run inside a quiet window: each arm holds its own ~100 GB host copy of the model,
# so production on 9931 must be down. The stock launcher defaults to port 9931 and
# binds 0.0.0.0, so this pins it to 9932; nothing here may bind 9931.
set -uo pipefail

HRX_LIB="$HOME/.cache/avalon/hrx-cmake/libhrx/src/binding/hip/libamdhip64.so.7.9999.0"
PROBES="$HOME/git/hrx-system/gfx1030-probes"
PORT=${PORT:-9932}
OUT="$HOME/.cache/avalon/hrx-sizes"
SIZES=${SIZES:-"64 300 800 2000 7000 33000 128000"}
# Reps per size on the SAME server. Two reps cannot show a trend; a slow decay over
# 5-10 repeats looks the same as no decay at two.
REPS=${REPS:-2}
# SIZES order is meaningful: repeat a size later in the ladder to tell a size effect
# apart from a warm-server effect. Each pass through the ladder is a leg, numbered
# in the output and in the thread csv names.
# Optional: run both arms under the interposing shim. Set on the server command line
# rather than exported, so the request scripts and curl do not each load it.
SHIM=${SHIM:-}
if [ -n "$SHIM" ]; then
  [ -f "$SHIM" ] || { echo "missing shim: $SHIM"; exit 2; }
fi
START=$(date +%s)
mkdir -p "$OUT"

[ -f "$HRX_LIB" ] || { echo "missing lib: $HRX_LIB"; exit 2; }
ss -tln 2>/dev/null | grep -q ":$PORT " && { echo "port $PORT already listening"; exit 2; }

say() { printf "%-6s target=%-6s %s\n" "$1" "$2" "$3"; }

# INT then TERM, and never leave the sampler running: a leftover sampler keeps
# forking and keeps writing into the next size's csv
stop_sampler() {
  local s=${1:-}
  [ -z "$s" ] && return 0
  kill -INT "$s" 2>/dev/null
  for j in $(seq 1 10); do kill -0 "$s" 2>/dev/null || break; sleep 1; done
  kill -TERM "$s" 2>/dev/null
  wait "$s" 2>/dev/null
}

run_arm() { # $1 = hrx | stock
  local arm=$1 pid=0 ready=0 leg=0 i n r
  echo "=== arm $arm (t+$(( $(date +%s) - START ))s) ==="
  local extra_env=()
  if [ -n "$SHIM" ]; then
    extra_env=(LD_PRELOAD="$SHIM")
  fi
  if [ "$arm" = hrx ]; then
    # the HRX launcher builds its own LD_PRELOAD (the port lib first) and takes any
    # extra preload through this variable
    env AVALON_HRX_LIB="$HRX_LIB" GGML_CUDA_HRX_SDMA=1 GGML_CUDA_MK=0 \
      AVALON_HRX_PRELOAD_EXTRA="${SHIM:-}" \
      AVALON_HRX_RDNA2_PORT=$PORT "$HOME/git/Avalon-stable/run-rdna2-hrx.sh" \
      >"$OUT/$arm.log" 2>&1 &
  else
    env "${extra_env[@]}" AVALON_RDNA2_PORT=$PORT "$HOME/git/Avalon-stable/run-rdna2.sh" \
      >"$OUT/$arm.log" 2>&1 &
  fi
  pid=$!

  for i in $(seq 1 900); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$arm: server exited early; log tail:"; tail -15 "$OUT/$arm.log"; return 1
    fi
    if curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -aq '"ok"'; then ready=1; break; fi
    sleep 1
  done
  if [ "$ready" -ne 1 ]; then
    echo "$arm: not healthy within 900 s; log tail:"; tail -15 "$OUT/$arm.log"
    kill -INT "$pid" 2>/dev/null; return 1
  fi
  echo "$arm: /health ok at t+$(( $(date +%s) - START ))s"

  for n in $SIZES; do
    leg=$((leg + 1))
    # short prompts need enough generated tokens for decode t/s to mean anything; long
    # ones keep it small so the request stays cheap
    np=32; [ "$n" -le 2000 ] && np=128
    python3 "$PROBES/make-size-req.py" "$n" "$OUT/req-$n.json" "$np" || return 1
    # THREADS=1 samples every thread across both reps: which threads burn CPU and
    # which sleep, with wait channels. The launcher execs the server, so the
    # launcher pid is the server pid.
    ts=""; [ -n "${THREADS:-}" ] && { bash "$PROBES/thread-sample.sh" "$pid" 3600 "$OUT/threads-$arm-$n-leg$leg.csv" & ts=$!; }
    for r in $(seq 1 "$REPS"); do
      # heartbeat: without it a client-side block between requests reads as a
      # server stall (2026-12-20: a hung driver was logged as a stalled 17k
      # request; the server logs show it never got one)
      echo "$arm: leg=$leg target=$n rep$r sending at t+$(( $(date +%s) - START ))s"
      python3 - "$PORT" "$OUT/req-$n.json" "$arm" "$n" "$r" "$leg" <<'PY'
import json, sys, urllib.request
port, path, arm, target, rep, leg = sys.argv[1:7]
body = json.load(open(path))
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/completion",
                                json.dumps(body).encode(), timeout=600) as r:
        d = json.load(r)
except Exception as e:
    print(f"{arm:<6} leg={leg:<3} target={target:<6} req{rep}: FAILED {type(e).__name__} {e}")
    raise SystemExit(1)
t = d.get("timings", {})
print("%-6s leg=%-3s target=%-6s req%s: prompt_n=%-6s prompt_ms=%-8.0f pp=%7.1f t/s  tg=%5.1f t/s"
      % (arm, leg, target, rep, t.get("prompt_n"), t.get("prompt_ms", 0.0),
         t.get("prompt_per_second", 0.0), t.get("predicted_per_second", 0.0)))
PY
      rc=$?
      if [ "$rc" -ne 0 ]; then
        echo "$arm: target=$n request $r failed or timed out; aborting the arm (a stalled server stays stalled)"
        stop_sampler "$ts"
        kill -INT "$pid" 2>/dev/null
        for j in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        kill -TERM "$pid" 2>/dev/null
        for j in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        kill -KILL "$pid" 2>/dev/null   # our own test server; the stall may swallow INT and TERM
        for j in $(seq 1 60); do ss -tln 2>/dev/null | grep -q ":$PORT " || break; sleep 1; done
        return 1
      fi
    done
    stop_sampler "$ts"
  done

  kill -INT "$pid" 2>/dev/null
  for i in $(seq 1 180); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    echo "$arm: INT did not stop it within 180 s; leaving it for a human"
    return 1
  fi
  wait "$pid" 2>/dev/null
  for i in $(seq 1 120); do
    ss -tln 2>/dev/null | grep -q ":$PORT " || break
    sleep 1
  done
  echo "$arm: server stopped at t+$(( $(date +%s) - START ))s"
}

run_arm stock
run_arm hrx

echo "== pool state per arm (last line each) =="
for arm in stock hrx; do
  printf "%-6s " "$arm"
  grep -aE "\[mem\] gpu" "$OUT/$arm.log" 2>/dev/null | grep -aE "hit .* probes" | tail -1 |
    grep -aoE "free [0-9]+ MiB|hit [0-9.]+% of [0-9]+ probes|fill [0-9]+ avg [0-9]+ max [0-9]+ us|wait avg [0-9]+ max [0-9]+ us" | tr '\n' ' '
  printf "\n"
done
echo "== kernel events since start =="
journalctl -k --since "@$START" --no-pager 2>/dev/null |
  awk '/gfxhub_error|bad_page|gpu reset|ring gfx_0.0.0: .*timeout/ { n++ }
       END { print "fault-class events:", n + 0 }'
