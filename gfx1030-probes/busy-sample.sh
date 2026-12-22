#!/usr/bin/env bash
# Sample the amdgpu busy percent at 100 Hz, so a request can be asked "was the GPU
# idle?" without any tooling that needs root or perf.
#
# gpu_busy_percent is a driver-maintained 0-100 value, updated per jiffy, so a 100 Hz
# read sees steps rather than a continuous signal. That is fine: what is being asked is
# the mean and the share of time below a threshold over a window of seconds.
#
# Cards are found by PCI ID, not by cardN: the numbering is not stable across boots.
#   usage: busy-sample.sh OUT_CSV SECONDS
set -uo pipefail
out=${1:?usage: busy-sample.sh OUT_CSV SECONDS}
secs=${2:-60}

R6900=1002:73BF   # RX 6900 XT, the card the RDNA2 port is tested on
R7900=1002:744C   # RX 7900 XT, the card production serves on

busy_path() { # $1 = PCI id
    for d in /sys/class/drm/card[0-9]*; do
        [ -e "$d/device/gpu_busy_percent" ] || continue
        grep -q "$1" "$d/device/uevent" 2>/dev/null && { echo "$d/device/gpu_busy_percent"; return 0; }
    done
    return 1
}

p6=$(busy_path "$R6900") || { echo "no card with PCI id $R6900"; exit 2; }
p7=$(busy_path "$R7900") || { echo "no card with PCI id $R7900"; exit 2; }

printf "t_ms,busy6900,busy7900\n" > "$out"
t0=$(date +%s%3N)
end=$(( t0 + secs * 1000 ))
while :; do
    now=$(date +%s%3N)
    [ "$now" -ge "$end" ] && break
    printf "%s,%s,%s\n" "$((now - t0))" "$(cat "$p6" 2>/dev/null)" "$(cat "$p7" 2>/dev/null)" >> "$out"
    sleep 0.01
done

awk -F, -v f="$out" '
    NR>1 { n++; s+=$2; if ($2>mx) mx=$2; if ($2<50) idle++ }
    END  { if (n==0) { printf "busy-sample: no samples in %s\n", f; exit }
           printf "busy-sample %s: samples=%d mean=%.1f%% max=%d%% idle(<50%%)=%.1f%%\n",
                  f, n, s/n, mx, 100*idle/n }' "$out"
