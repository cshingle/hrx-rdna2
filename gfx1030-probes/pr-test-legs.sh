#!/usr/bin/env bash
# HELD - do not run until testing is allowed. Three test legs for the rebased knob pair
# (/tmp/opencode/avalon-knob-pr) on the 6900 XT, which is free while prod serves the 7900.
# No window needed for these; they are small-footprint (no server boot, no big VRAM).
set -uo pipefail
BIN=${BIN:-/tmp/opencode/avalon-knob-pr/build/bin/test-hrx-readback}
HRX=${HRX:-/tmp/opencode/hrx-lib-main/libhrx/src/binding/hip/libamdhip64.so.7}
[ -x "$BIN" ] || { echo "missing $BIN - build it: cmake --build /tmp/opencode/avalon-knob-pr/build --target test-hrx-readback"; exit 2; }
[ -f "$HRX" ] || { echo "missing $HRX"; exit 2; }
HIP_VISIBLE_DEVICES=0 bash -c 'ss -tln | grep -q ":9932 " && echo "port note: irrelevant here"; true'
echo "=== leg 1: stock runtime (expect skip: no hrx runtime) ==="
timeout 300 env HIP_VISIBLE_DEVICES=0 "$BIN" 2>&1 | grep -E 'hrx runtime|failures|SKIP' | head -3
echo "=== leg 2: HRX, knob unset (DMA route) ==="
timeout 300 env HIP_VISIBLE_DEVICES=0 LD_PRELOAD="$HRX" "$BIN" 2>&1 | grep -E 'hrx runtime|failures' | head -2
echo "=== leg 3: HRX, knob=1 (copy-kernel route) ==="
timeout 300 env HIP_VISIBLE_DEVICES=0 LD_PRELOAD="$HRX" GGML_CUDA_HRX_GET_KERNEL=1 "$BIN" 2>&1 | grep -E 'hrx runtime|failures' | head -2
echo "=== pass rule: leg1 skip-or-clean, legs 2-3 failures : 0 ==="
