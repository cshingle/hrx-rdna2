#!/usr/bin/env bash
# 6900 server-level check of the merged PR #1 lib: is the Avalon readback knob
# still needed? Four arms, same binary, same box, port 9932, run inside a quiet
# window (each boot holds ~100 GB of host; prod on 9931 must be down).
#   hrx-knob0  merged lib, GGML_CUDA_HRX_GET_KERNEL=0  (the claim to test)
#   hrx-knob1  merged lib, knob ON (reference = launcher default)
#   stock      no preload, run-rdna2.sh authoritative config
#   hrx-ub4k   merged lib, knob OFF, -ub 4096 (bilboquet's batch-count question)
set -uo pipefail

MERGED="/tmp/opencode/hrx-merged-build/libhrx/src/binding/hip/libamdhip64.so.7"
PROBES="$HOME/git/hrx-system/gfx1030-probes"
OUT="$HOME/.cache/avalon/hrx-patch-6900"
PORT=9932
[ -f "$MERGED" ] || { echo "missing merged lib: $MERGED"; exit 2; }
mkdir -p "$OUT"
RES="$OUT/results.txt"
START=$(date +%s)
say() { echo "[$(( $(date +%s) - START ))s] $*"; }

wait_gone() { # pid: only the exit returns the RSS; wait the pid, not the port
  local pid=$1 i
  for i in $(seq 1 240); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
  kill -TERM "$pid" 2>/dev/null
  for i in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
  kill -KILL "$pid" 2>/dev/null   # our own test server only
  for i in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
  return 1
}

run_arm() { # $1=arm name, $2=reps, rest: extra server args
  local arm=$1 reps=$2 pid=0 ready=0 n r leg=0
  shift 2
  say "arm $arm start"
  if [ "$arm" = stock ]; then
    env AVALON_RDNA2_PORT=$PORT "$HOME/git/Avalon-stable/run-rdna2.sh" "$@" \
      >"$OUT/$arm.log" 2>&1 &
  else
    env AVALON_HRX_LIB="$MERGED" AVALON_HRX_RDNA2_PORT=$PORT "$HOME/git/Avalon-stable/run-rdna2-hrx.sh" "$@" \
      >"$OUT/$arm.log" 2>&1 &
  fi
  pid=$!
  for r in $(seq 1 900); do
    if ! kill -0 "$pid" 2>/dev/null; then
      say "$arm: server exited early; log tail:"; tail -15 "$OUT/$arm.log"; return 1
    fi
    if curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -aq '"ok"'; then ready=1; break; fi
    sleep 1
  done
  if [ "$ready" -ne 1 ]; then
    say "$arm: not healthy within 900 s; killing our server"
    wait_gone "$pid"; return 1
  fi
  say "$arm: /health ok"
  local sizes="5000 66000 172000"
  [ "$arm" = hrx-ub4k ] && sizes="5000 66000"
  for n in $sizes; do
    leg=$((leg + 1))
    python3 "$PROBES/make-size-req.py" "$n" "$OUT/req-$n.json" 32 || { wait_gone "$pid"; return 1; }
    for r in $(seq 1 "$reps"); do
      say "$arm leg=$leg target=$n rep=$r sending"
      timeout 620 python3 - "$PORT" "$OUT/req-$n.json" "$arm" "$n" "$r" "$leg" <<'PY' | tee -a "$RES"
import json, sys, urllib.request
port, path, arm, target, rep, leg = sys.argv[1:7]
body = json.load(open(path))
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/completion",
                                json.dumps(body).encode(), timeout=600) as r:
        d = json.load(r)
except Exception as e:
    print(f"{arm:<10} leg={leg:<2} target={target:<6} req{rep}: FAILED {type(e).__name__} {e}")
    raise SystemExit(1)
t = d.get("timings", {})
print("%-10s leg=%-2d target=%-6d req%s: prompt_n=%-6s prompt_ms=%-8.0f pp=%7.1f t/s  tg=%5.1f t/s"
      % (arm, int(leg), int(target), rep, t.get("prompt_n"), t.get("prompt_ms", 0.0),
         t.get("prompt_per_second", 0.0), t.get("predicted_per_second", 0.0)))
PY
      if [ "${PIPESTATUS[0]}" -ne 0 ]; then
        say "$arm leg=$leg target=$n rep=$r FAILED; aborting arm (a stalled server stays stalled)"
        wait_gone "$pid"; return 1
      fi
    done
  done
  wait_gone "$pid" || { say "$arm: server would not exit"; return 1; }
  say "arm $arm done"
}

# knob OFF first: it is the claim under test; if it crawls we want the number
# before the reference arms warm anything up.
export GGML_CUDA_HRX_GET_KERNEL=0; run_arm hrx-knob0 2
export GGML_CUDA_HRX_GET_KERNEL=1; run_arm hrx-knob1 1
export GGML_CUDA_HRX_GET_KERNEL=0; run_arm hrx-ub4k 1 -ub 4096
unset GGML_CUDA_HRX_GET_KERNEL;   run_arm stock 2
say "WINDOW-DONE rc=$?"
