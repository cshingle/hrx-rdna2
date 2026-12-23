#!/usr/bin/env bash
# HELD - window-only script (touches the 7900 XT, prod's card). Purpose: close the 8%
# fill-contention cause question - is the fork-serialized-D2H-under-H2D-fills behavior
# HRX-wide (upstream lib shows it too) or RDNA2-port-specific. Upstream cannot run the 6900,
# so this A/B only exists on RDNA3. ~5 min total.
# Run inside a quiet window (prod down). Ordinals: stock/fork -> 7900=1, upstream -> 7900=0.
set -uo pipefail
P=${P:-$HOME/git/hrx-system/gfx1030-probes}
MAIN=${MAIN:-/tmp/opencode/hrx-lib-main/libhrx/src/binding/hip/libamdhip64.so.7}
UP=${UP:-/tmp/opencode/hrx-lib-up/libhrx/src/binding/hip/libamdhip64.so.7}
BIN=$P/d2h-hip
[ -x "$BIN" ] && [ -f "$MAIN" ] && [ -f "$UP" ] || { echo "missing d2h-hip / main lib / up lib"; exit 2; }
for lib in none "$MAIN" "$UP"; do
  if [ "$lib" = none ]; then
    ord=$(timeout 180 ~/git/Avalon-stable/build-dec21/bin/llama-server --list-devices 2>/dev/null \
          | sed -n '/7900 XT/{s/.*ROCm\([0-9][0-9]*\).*/\1/;p;}' | head -1)
    echo "=== stock, 7900 ordinal=$ord ==="
    timeout 300 env HIP_VISIBLE_DEVICES="$ord" "$BIN" 0 8192 fill 2>&1 | tail -2
  else
    ord=$(timeout 180 env LD_PRELOAD="$lib" ~/git/Avalon-stable/build-dec21/bin/llama-server --list-devices 2>/dev/null \
          | sed -n '/7900 XT/{s/.*ROCm\([0-9][0-9]*\).*/\1/;p;}' | head -1)
    [ -n "$ord" ] || { echo "lib $lib: 7900 not enumerable"; continue; }
    echo "=== $lib, 7900 ordinal=$ord ==="
    timeout 300 env HIP_VISIBLE_DEVICES="$ord" LD_PRELOAD="$lib" "$BIN" 0 8192 fill 2>&1 | tail -2
  fi
done
echo "=== read (gs15 measured): stock 57.5 ms, fork 81.8 ms, upstream 81.9 ms on the 7900."
echo "    fork == upstream => the D2H-behind-fill serialization is inherited HRX scheduling, not"
echo "    a port regression; it exists on RDNA3 too (no crawl there, just serialization at full rate)."
