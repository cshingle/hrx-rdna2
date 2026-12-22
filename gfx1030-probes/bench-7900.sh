#!/usr/bin/env bash
# one bench pass on the 7900 XT under one HRX lib build (fork main vs upstream@ca2bea57ff).
# prod must be DOWN - the 7900 XT carries prod's VRAM. the binary is the prod build-dec21 (no
# readback knob inside), so the arms differ only in the preloaded HRX lib. the 7900 XT ordinal
# is probed per lib: stock avalon-1213 saw only the gfx1100 as ordinal 0, the fork enumerates
# 6900=0, 7900=1, and upstream@ca2bea57ff may do either - wrong pair = silent CPU fallback.
#
# usage: HRX_LIB=/path/to/libamdhip64.so bench-7900.sh <label>
# env:   OUT (default ~/.cache/avalon/hrx-census), PORT (9933), REQ (req-16000.json)
set -euo pipefail
arm=${1:?usage: HRX_LIB=/path/to/lib bench-7900.sh <label>}
OUT=${OUT:-$HOME/.cache/avalon/hrx-census}
PORT=${PORT:-9933}
REQ=${REQ:-$HOME/.cache/avalon/hrx-sizes/req-16000.json}
HRX_LIB=${HRX_LIB:?set HRX_LIB to the libamdhip64.so to bench, or none for the stock runtime}
BIN=$HOME/git/Avalon-stable/build-dec21/bin/llama-server
pre_env=()
if [ "$HRX_LIB" != none ]; then
  [ -f "$HRX_LIB" ] || { echo "missing lib: $HRX_LIB"; exit 2; }
  pre_env=(LD_PRELOAD="$HRX_LIB")
fi
[ -f "$REQ" ] || { echo "missing request: $REQ"; exit 2; }
mkdir -p "$OUT"
ss -tln 2>/dev/null | grep -q ":$PORT " && { echo "port $PORT already listening"; exit 2; }
log=$OUT/$arm.log
: > "$log"

ord=$(timeout 180 env "${pre_env[@]}" "$BIN" --list-devices 2>/dev/null \
      | sed -n '/7900 XT/{s/.*ROCm\([0-9][0-9]*\).*/\1/;p;}' | head -1)
if [ -z "$ord" ]; then
  echo "$arm: the 7900 XT is not enumerable under this runtime; probe says:"
  timeout 180 env "${pre_env[@]}" "$BIN" --list-devices 2>&1 | head -8
  exit 2
fi
echo "$arm: lib=$HRX_LIB 7900 XT ordinal=$ord"

REPO="$HOME/.cache/huggingface/hub/models--freriadoc--Qwen3.8-Flash-Next-Avalon-GGUF"
cd "$REPO/snapshots/$(cat "$REPO/refs/main")"

# prod flags from Avalon-stable/run.sh, port 9933, localhost only
env HIP_VISIBLE_DEVICES="$ord" "${pre_env[@]}" GGML_CUDA_MOE_RING_CPU=0 \
    "$BIN" \
    -m Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf \
    --mmproj mmproj-F16.gguf --no-mmproj-offload --image-min-tokens 1024 \
    -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --metrics --parallel 1 --cache-ram 12288 \
    -md MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf --spec-type ngram-simple,draft-mtp \
    -ubd 256 -ctkd q8_0 -ctvd q8_0 \
    --alias bench-7900 --host 127.0.0.1 --port "$PORT" \
    > "$log" 2>&1 &
pid=$!

ready=0
for _ in $(seq 1 240); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ready=1; break; }
  kill -0 "$pid" 2>/dev/null || break
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  echo "$arm: not healthy within 240 s or died early; log tail:"
  tail -15 "$log"
  kill -INT "$pid" 2>/dev/null || true
  exit 1
fi
echo "$arm: /health ok"

sleep 15                 # let boot-time traffic settle
timeout 700 python3 - "$PORT" "$REQ" "$arm" "$OUT" <<'PY'
import json, os, sys, time, urllib.request
port, path, arm, outdir = sys.argv[1:5]
body = json.load(open(path))
body["seed"] = 42            # fixed seed + greedy: content files comparable across arms
body["temperature"] = 0
t0 = time.time()
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/completion",
                                json.dumps(body).encode(), timeout=600) as r:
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
kill -INT "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
exit $rc
