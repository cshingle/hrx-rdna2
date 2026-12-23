#!/usr/bin/env bash
# One request, one arm, two questions at once:
#   1. which stream family did each copy ride? (the arbiter shim, per-request)
#   2. was the GPU idle while the host waited? (busy-sample.sh at ~100 Hz)
#
# The shim counts across the whole process life, so counters are zeroed with SIGUSR2
# after boot settles and dumped with SIGUSR1 right after the request: the dump is that
# request's traffic only. The dump is printf'd by the shim, so it lands in the arm log.
#
# Run inside a quiet window: production on 9931 must be down, since the arm holds its
# own ~90 GB host copy. Nothing here may bind 9931.
#
#   usage: census-16k.sh hrx|stock
#     PORT=9932  REQ=~/.cache/avalon/hrx-sizes/req-16000.json  NPS=32
set -uo pipefail
arm=${1:?usage: census-16k.sh hrx|stock}
PORT=${PORT:-9932}
OUT=${OUT:-$HOME/.cache/avalon/hrx-census}
EXTRA=${EXTRA:-}                       # extra server flags, forwarded through the launcher
PROBES=$HOME/git/hrx-system/gfx1030-probes
SHIM=$PROBES/alloc-shim.so
HRX_LIB=$HOME/.cache/avalon/hrx-cmake/libhrx/src/binding/hip/libamdhip64.so.7.9999.0
REQ=${REQ:-$HOME/.cache/avalon/hrx-sizes/req-16000.json}

mkdir -p "$OUT"
ss -tln 2>/dev/null | grep -q ":$PORT " && { echo "port $PORT already listening"; exit 2; }
# the hrx launcher now defaults the readback knob to 1; a knob-off pass must export GGML_CUDA_HRX_GET_KERNEL=0
hk=unset; hs=unset; [ "$arm" = hrx ] && { hk="${GGML_CUDA_HRX_GET_KERNEL:-1}"; hs="${SDMA:-1}"; }
echo "$arm: knobs: GET_SDMA=$hs GET_KERNEL=$hk ZONE_XFER=${GGML_CUDA_MOE_ZONE_XFER:-unset} WAIT_YIELD=${GGML_CUDA_MOE_WAIT_YIELD:-unset}"
[ -f "$SHIM" ] || { echo "missing shim: $SHIM (gcc -O2 -D__HIP_PLATFORM_AMD__ -shared -fPIC -o alloc-shim.so alloc-shim.c -I/opt/rocm/include -ldl -lpthread)"; exit 2; }
[ -f "$REQ" ]  || { echo "missing request: $REQ"; exit 2; }
[ "$arm" != hrx ] || [ -f "$HRX_LIB" ] || { echo "missing lib: $HRX_LIB"; exit 2; }

log=$OUT/${arm}${LABEL:+-$LABEL}.log
reqout=$OUT/${arm}${LABEL:+-$LABEL}-request.txt
busy=$OUT/busy-${arm}${LABEL:+-$LABEL}.csv
: > "$log"

if [ "$arm" = hrx ]; then
  extra="$SHIM"; [ "${NOSHIM:-0}" = 1 ] && extra=""
  env AVALON_HRX_LIB="$HRX_LIB" GGML_CUDA_HRX_SDMA="${SDMA:-1}" GGML_CUDA_MK=0 \
      GGML_CUDA_HRX_GET_KERNEL="$hk" AVALON_HRX_PRELOAD_EXTRA="$extra" AVALON_HRX_RDNA2_PORT=$PORT \
      "$HOME/git/Avalon-stable/run-rdna2-hrx.sh" $EXTRA > "$log" 2>&1 &
else
  stock_pre="$SHIM"; [ "${NOSHIM:-0}" = 1 ] && stock_pre=""
  env LD_PRELOAD="$stock_pre" AVALON_RDNA2_PORT=$PORT \
      "$HOME/git/Avalon-stable/run-rdna2.sh" $EXTRA > "$log" 2>&1 &
fi
pid=$!   # the launcher execs the server, so this pid is the server

ready=0
for i in $(seq 1 900); do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "$arm: server exited early; log tail:"; tail -15 "$log"; exit 1
  fi
  if curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -aq '"ok"'; then ready=1; break; fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  echo "$arm: not healthy within 900 s; log tail:"; tail -15 "$log"
  kill -INT "$pid" 2>/dev/null; exit 1
fi
echo "$arm: /health ok"

# the banner says which shim is loaded; the old one read "allocation and sync"
grep -aqm1 'alloc-shim: interposing' "$log" && echo "$arm: shim loaded" || echo "$arm: NO SHIM BANNER - counts will be empty"

sleep 15                 # let boot-time traffic settle before zeroing
# NOSHIM: the server has no handler for these signals; USR2 would kill it (gs6 artifact, journal 9.125)
[ "${NOSHIM:-0}" = 1 ] || kill -USR2 "$pid" 2>/dev/null || { echo "$arm: no shim to signal"; }
sleep 2

bash "$PROBES/busy-sample.sh" "$busy" 420 &
samp=$!

# optional request-window samplers (9.79 window). perf needs perf_event_paranoid<=1
# (no passwordless sudo here, so the sysctl is raised by the user before the window);
# the thread sampler works at any privilege.
perfpid=""
[ "${PERF:-0}" = 1 ] && { perf record -F 99 -g --call-graph dwarf,32768 \
    -o "$OUT/perf-$arm.data" -p "$pid" & perfpid=$!; }
tsamp=""
[ "${THREADS:-0}" = 1 ] && { bash "$PROBES/thread-sample.sh" "$pid" 420 \
    "$OUT/threads-$arm-$(basename "${REQ:-req}" .json).csv" & tsamp=$!; }

t0=$(date +%s%3N)
python3 - "$PORT" "$REQ" "$arm" "$OUT" > "$reqout" 2>&1 <<'PY'
import json, os, sys, time, urllib.request
port, path, arm, outdir = sys.argv[1:5]
body = json.load(open(path))
body["seed"] = 42            # fixed seed so completion content is comparable across arms (same graphs config)
body["temperature"] = 0      # greedy: content cmp only means something if sampling is deterministic
t0 = time.time()
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/completion",
                                json.dumps(body).encode(),
                                timeout=float(os.environ.get("REQ_TIMEOUT", 600))) as r:
        d = json.load(r)
except Exception as e:
    print(f"{arm}: FAILED {type(e).__name__} {e} after {time.time()-t0:.1f}s")
    raise SystemExit(1)
open(os.path.join(outdir, f"{arm}-content.txt"), "w").write(d.get("content", ""))
t = d.get("timings", {})
print("%s: wall=%.1fs prompt_n=%s prompt_ms=%.0f pp=%.1f t/s tg=%.1f t/s stop=%s tokens=%s"
      % (arm, time.time()-t0, t.get("prompt_n"), t.get("prompt_ms", 0.0),
         t.get("prompt_per_second", 0.0), t.get("predicted_per_second", 0.0),
         d.get("stop_type", "?"), d.get("tokens", "?")))
PY
rc=$?
wall=$(( $(date +%s%3N) - t0 ))

[ "${NOSHIM:-0}" = 1 ] || kill -USR1 "$pid" 2>/dev/null; sleep 2
kill -TERM "$samp" 2>/dev/null; wait "$samp" 2>/dev/null
# INT tells perf to flush and exit; the dwarf call-graph data lands in perf-$arm.data
[ -n "$perfpid" ] && { kill -INT "$perfpid" 2>/dev/null; wait "$perfpid" 2>/dev/null; }
[ -n "$tsamp" ] && { kill -TERM "$tsamp" 2>/dev/null; wait "$tsamp" 2>/dev/null; }
# the sampler dies on TERM, so its own summary never runs; print it here instead
awk -F, -v n="$busy" 'NR>1{k++; s+=$2; if($2>mx)mx=$2; if($2<50)idl++}
  END{if(k==0){printf "busy-sample %s: no samples\n", n; exit}
      printf "busy-sample %s: samples=%d mean=%.1f%% max=%d%% idle(<50%%)=%.1f%%\n",
             n, k, s/k, mx, 100*idl/k}' "$busy"
cat "$reqout"
echo "$arm: request wall=${wall} ms rc=$rc"

kill -INT "$pid" 2>/dev/null
for i in $(seq 1 90);  do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
kill -TERM "$pid" 2>/dev/null
for i in $(seq 1 90);  do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
for i in $(seq 1 60);  do ss -tln 2>/dev/null | grep -q ":$PORT " || break; sleep 1; done
echo "$arm: server stopped; log=$log busy=$busy"
grep -aE 'alloc-shim|memcpyAsync|StreamCreateTransfer|rejected|streams registered|dispatch by stream family|launch |launch sites|distinct launch|\+0x' "$log" | tail -60
exit 0   # the NOSHIM grep above exits 1 when nothing matches
