# gfx1030 probe and bench scripts

The measurement tools behind the RDNA2 campaign's README table, promised on
freriadoc/Avalon issue 190. They were written for one box (24 cores, an RX
6900 XT plus a 7900 XT, paths under `~`, ports 9932/9933); adapt paths,
model files and request files to yours. Nothing here is supported code.

Server-side harness
- `ab-prefill.sh`, `ab-sizes.sh`: the size ladder - stock vs HRX prefill
  across prompt sizes, alternating arms, median of reps.
- `census-16k.sh`: one 16k request per arm, two questions: which queue
  family each copy rode (`alloc-shim.c`, preloaded, SIGUSR1 dump) and
  whether the GPU was busy while the host waited (`busy-sample.sh`).
  It references the campaign's Avalon launchers; point it at yours.
  Per-arm overrides: OUT, PORT, LABEL (keeps each arm's own log), EXTRA
  (extra server flags), REQ_TIMEOUT; the knobs: line prints resolved values.
- `bench-7900.sh`: one bench pass on the RDNA3 control card under one HRX
  lib, with the per-lib device-ordinal probe (the ordinal and the preload
  are a pair; wrong pair = silent CPU fallback).
- `fill-ab-7900.sh`: the D2H fill-contention A/B (stock / fork / upstream)
  on the RDNA3 card - the shape where HRX serializes at full rate; on
  gfx1030 run `d2h-hip fill` instead.
- `pr-test-legs.sh`: the readback-knob legs (stock / HRX DMA / HRX
  knob=1) against a built `test-hrx-readback`.

Standalone copy probes (no bazel, link or preload by hand)
- `d2h-hip.cpp`: the main one. Linked against stock ROCm, kernel launched
  with <<< >>>, so LD_PRELOAD swaps the runtime under test. Modes:
  kernel|memset|mixed busy, burst (72 x 3 MiB pinned D2H), fill (adds a
  pageable H2D fill stream), server (fill + a spin per copy),
  legacy|legacyfill (the same burst on the LEGACY default stream, the
  family a server fills with launches), sample|samplefill (a second
  thread hammering tiny kernels - the on-card sampling shape); env
  PRESSURE (VRAM GiB held), CPULOAD (host spinner threads), BACKLOG
  (N tiny launches queued ahead of the copies). None of these shapes
  reproduced the server's crawl - that needs the real server.
- `d2h-probe.cpp`: same shapes through dlopen, so it runs against any
  libamdhip64 without linking it.
- `busy-kernel.hip`: the clock64 spin kernel used by the kernel-busy legs.
  Build: `hipcc --offload-arch=gfx1030 --offload-arch=gfx1100`.

Enablement-era probes (kept for reference)
- `blit.c`: the source the embedded `blit_gfx1030.inl` is generated from.
- `async.c`, `apisurface.cu`, `bounce-repro.hip`, `allocprobe.hip`: early
  queue, API-surface and bounce-buffer investigations.

What they found is in the fork README's Status section: prefill parity via
the readback knob, the ~30 MB/s busy-stream D2H crawl only inside the real
server on gfx1030, and no standalone shape that reproduces it.
