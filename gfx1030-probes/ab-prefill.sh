#!/usr/bin/env bash
# A/B of MoE-streamed prefill on the RX 6900 XT under the HRX port, over two
# axes: copies on SDMA transfer streams vs the fork's kill switch
# (GGML_CUDA_HRX_SDMA=0), and the multi-task kernel on/off (GGML_CUDA_MK=0).
# Same server binary, same library; only the environment differs.
#
# Why two axes: run-rdna2.sh (the authoritative stock 6900 config, where prefill
# runs 1400-1500 t/s) pins GGML_CUDA_MK=0, while run-rdna2-hrx.sh leaves MK at
# its default, which is on. So the recorded HRX 413-424 t/s had MK on; the MK
# axis has to be measured before the SDMA delta is read against the stock number.
#
# Run inside a quiet window. Each boot keeps its own host copy of the model
# (~100 GB), so production on 9931 must be down; see the quiet-window skill and
# the stop hang in addendum 9.45 - park the main session on cloud and confirm
# prod is idle before stopping it.
set -uo pipefail

LIB="$HOME/.cache/avalon/hrx-cmake/libhrx/src/binding/hip/libamdhip64.so.7.9999.0"
PROBES="$HOME/git/hrx-system/gfx1030-probes"
PORT=9932
OUT="$HOME/.cache/avalon/hrx-ab"
START=$(date +%s)
mkdir -p "$OUT"

[ -f "$LIB" ] || { echo "missing lib: $LIB"; exit 2; }
[ -f "$PROBES/prefill-req.json" ] || {
    echo "missing request; run make-prefill-req.py first"; exit 2; }

measure() { # $1 = variant name, $2 = GGML_CUDA_HRX_SDMA, $3 = GGML_CUDA_MK
  local name=$1 sdma=$2 mk=$3 pid=0 ready=0 i
  local mklabel=on
  [ "$mk" = "0" ] && mklabel=off
  echo "== variant $name (SDMA=$sdma MK=$mklabel) =="

  # MK is on unless GGML_CUDA_MK is set to 0; the stock launcher pins it off,
  # the HRX one leaves it alone, so it is a second axis here.
  local envargs=(AVALON_HRX_LIB="$LIB" GGML_CUDA_HRX_SDMA="$sdma"
                 AVALON_HRX_RDNA2_PORT=$PORT)
  if [ "$mk" = "0" ]; then envargs+=(GGML_CUDA_MK=0); fi
  env "${envargs[@]}" "$HOME/git/Avalon-stable/run-rdna2-hrx.sh" \
    >"$OUT/$name.log" 2>&1 &
  pid=$!

  for i in $(seq 1 600); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$name: server exited early; log tail:"
      tail -15 "$OUT/$name.log"
      return 1
    fi
    if curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -aq '"ok"'; then
      ready=1
      break
    fi
    sleep 1
  done
  if [ "$ready" -ne 1 ]; then
    echo "$name: not healthy within 600 s; log tail:"
    tail -15 "$OUT/$name.log"
    kill -INT "$pid" 2>/dev/null
    return 1
  fi
  echo "$name: /health ok at t+$(( $(date +%s) - START ))s"

  python3 - "$PORT" "$PROBES/prefill-req.json" <<'PY'
import json, sys, urllib.request
port, req_path = sys.argv[1], sys.argv[2]
body = json.load(open(req_path))
for n in (1, 2):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/completion",
                                json.dumps(body).encode(), timeout=1800) as r:
        d = json.load(r)
    t = d.get("timings", {})
    print("  req%d: prompt_n=%s cache_n=%s prompt_ms=%s pp=%.1f t/s tg=%.1f t/s"
          % (n, t.get("prompt_n"), t.get("cache_n"),
             round(t.get("prompt_ms", 0.0)), t.get("prompt_per_second", 0.0),
             t.get("predicted_per_second", 0.0)))
PY

  # The fork prints no line naming which copy path it took, so the on/off evidence
  # is the measured delta between the SDMA and non-SDMA variants, not a marker.
  echo "$name: journal $(grep -a -m1 '^journal: ' "$OUT/$name.log" | cut -d' ' -f2)"

  kill -INT "$pid" 2>/dev/null
  for i in $(seq 1 120); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    echo "$name: INT did not stop it within 120 s; leaving it for a human"
    return 1
  fi
  wait "$pid" 2>/dev/null
  # The port must stop listening before the next boot: the model copy is huge.
  for i in $(seq 1 120); do
    ss -tln 2>/dev/null | grep -q ":$PORT " || break
    sleep 1
  done
  echo "$name: server stopped"
}

# A reproduces the historical HRX boot (SDMA copy streams, MK on) as an anchor
# for the recorded 413-424 t/s; B isolates the SDMA contribution; C/D match the
# stock launcher's MK=0 config, where the stock reference is 1400-1500 t/s.
# On is passed as 1, never as a word: the fork reads the switch with
# getenv && atoi(...) == 0, so any non-numeric value counts as off.
measure A-sdma-mk-on   1 ""
measure B-plain-mk-on  0 ""
measure C-sdma-mk-off  1 0
measure D-plain-mk-off 0 0

echo "== kernel events since start =="
journalctl -k --since "@$START" --no-pager 2>/dev/null |
  awk '/gfxhub_error|bad_page|gpu reset|ring gfx_0.0.0: .*timeout/ { n++ }
       END { print "fault-class events:", n + 0 }'
echo "== VRAM now =="
rocm-smi --showmeminfo vram 2>/dev/null | grep -aE "GPU\[[01]\]" | head -4
