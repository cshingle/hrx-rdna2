# HRX System

## This fork: RDNA2 support line (cshingle/hrx-rdna2)

A public product fork of [ROCm/hrx-system](https://github.com/ROCm/hrx-system)
developing RDNA2 (GC 10) support. Developed and validated on an RX 6900 XT
(gfx1030) with an RX 7900 XT (gfx1100) as the regression control.

Scope: the work sits where llama.cpp runs - the HIP compatibility binding
(`libhrx/src/binding/hip`), its device layer (`libamdf`), the shared runtime's
AMD GPU driver, and their conformance tests. Loom - most of this repository by
volume - is largely out of scope for this effort: llama.cpp's path never
enters the compiler, the language, or the model-serving stack, and nothing in
this fork's RDNA2 work changes them (one host-tools build flag aside).

### Goals
1. Boot a production-shaped MoE inference server (llama.cpp style) end to
   end under the HRX HIP runtime on gfx1030.
2. Fix what the bring-up exposes: queue placement, VM memory policy, AQL
   encoding and queue programs, and API reporting gaps.
3. Keep durable conformance coverage for each failure class found, in the
   upstream test tree where it fits.

### Layout
- `main`: this fork's working line. Validated upstream bases plus the
  fork commits, one commit per fix. Clone and build this branch.
- `upstream`: mirror of `ROCm/hrx-system`. Sync it by fast-forwarding,
  merge into `main`, and re-run the gate suite before `main` advances.
- Individual fixes may be proposed upstream as standalone bug reports or
  pull requests; the fork does not depend on upstream acceptance.

### Status (2026-12-24)
- gfx1030 server boots and serves under HRX: chat and MTP speculative
  decode work, with measured parity against stock ROCm on matmul compute
  and copy bandwidth, prefill within 0.5 % at 5k/66k/172k prompts (table
  below), and decode indistinguishable between the two runtimes.
- The ~3x prefill gap was found and fixed in this fork: the fork's own
  gfx1030 blit kernel tested `(src | dst) & 15` per 16-byte piece and
  copied unaligned pieces byte by byte, at ~25 MB/s to pinned host memory
  even on an idle stream. Avalon's readbacks (prompt checkpoints, shifted
  by small headers; the expert routing table when the prefill ring's CPU
  share covers the batch) are largely unaligned, so they hit that path.
  One ISA word clears the gate so every full piece takes the dwordx4 path
  aligned pieces already used: PR #1, authored by bilboquet, merged. RDNA2
  compute queues run in SH_MEM_ALIGNMENT_MODE_UNALIGNED, so the wide
  access is correct at any address; unaligned dwordx4 data correctness is
  verified on a 6900 XT here (`gfx1030-probes` branch, `d4-unaligned.hip`)
  and on a 6800 XT by bilboquet.

  Prefill, same binary and server config, merged lib, prompt_ms medians
  (2 reps per size; knob-on 1 rep), no measurement instruments, one
  request at a time, 6900 XT:

  | prompt tokens | stock | HRX, knob off | HRX, knob on | knob off vs stock |
  |---:|---:|---:|---:|---:|
  | 4,995 | 6,018 ms | 5,899 ms | 5,972 ms | -2.0 % |
  | 68,993 | 44,917 ms | 45,048 ms | 45,106 ms | +0.3 % |
  | 183,295 | 123,953 ms | 124,565 ms | 124,403 ms | +0.5 % |

  Read it this way: with the blit fix, knob off matches knob on within
  +-0.3 % at every size, and HRX tracks stock within 0.5 %. The knob-era
  loss this replaced was 2.8 s at 16k, 8.6 s at 34k and 8.8 s at 69k per
  prompt on the same binary. The 5k row swings a few percent with the
  window like everything on this box; 66k and 172k repeated within 0.3 %.

- The stream-level SDMA transfer export shipped: hipHRXStreamCreateTransfer
  binds a stream to the device's transfer queue, and RDNA2's SDMA 5.2.0
  host-coherent payload is now described. Both are offered upstream from
  this fork as `pr/hip-transfer-streams` and
  `pr/sdma-5-2-0-host-coherent-payload`.
- Open here, cause not established: on the `main`-based build the HRX arm's
  whole-request wall ran 14.4 and 16.6 s above its own prompt eval time in two
  reps, against 1.0 and 0.9 s on stock, with the HRX expert pool doing about
  2x the probes (1.26M against 0.63M) and 1.5x the fills (35.8k against 23.5k)
  of the same request. Earlier windows sometimes matched (11.5 s against
  11.5 s), so this is not constant. Prompt eval time is not affected, so the
  prefill table above stands; the missing time is outside that measurement and
  needs per-request timestamps (queue, prompt start and end, decode end)
  before anything is claimed about it.
- Open upstream: the gfx1030 queue-class budget - the family exposes one
  indivisible execution resource, so the least-priority queue class is
  refused once other classes are held.
- Coverage added here: unaligned wide-access conformance tests in
  `libhrx/cts`, the SDMA 5.2.0 format and memory-site unit tests, and the
  `hip_transfer_stream_test` CTS; the CTS queue tier passes on gfx1030.

### Config that affects performance
The readback workaround is a knob in the consumer (the llama.cpp fork's ggml
CUDA/HIP backend), not in HRX:

- `GGML_CUDA_HRX_GET_KERNEL`: a D2H tensor read into a pinned host
  destination takes the copy-kernel route instead of the DMA when the
  process runs under the HRX runtime. Not needed since the blit fix in
  the Status section (measured equal within noise), but kept as
  protection for a run against an unpatched HRX lib. Default off in that
  fork; its RDNA2 launchers set it to 1, which costs nothing on a
  patched lib. Set to `0` to force the DMA. Inert under the stock
  runtime; a pageable destination takes the DMA either way; reads below
  the kernel's minimum fall to the DMA as well.
- The SDMA transfer-queue variant of the same read
  (`hipHRXStreamCreateTransfer`) was measured too: functional, no gain at
  16k/33k/66k prompts or at 512-token decode, so it was not adopted.

The fix was runtime-side and it landed in this fork: one ISA word in the
fork's own blit kernel (PR #1). It was never the DMA that was slow - the
DMA never ran these reads; the promoted blit program took the byte path.

### How we run it

The setup behind the table above, so others can start from the same point.
Nothing here is system-side: HRX is a userspace runtime preloaded over stock
ROCm, so the kernel (Ubuntu, 7.0.0-44-generic) and the amdgpu driver keep
their stock configuration.

Box: RX 6900 XT (gfx1030) as the test card, RX 7900 XT (gfx1100) as the
regression control, ROCm 7.2.4 (HIP and hsa-runtime).

Build the HIP runtime library from this repo:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang \
        -DCMAKE_CXX_COMPILER=/opt/rocm/lib/llvm/bin/clang++
    cmake --build build --target libhrx_src_binding_hip_amdhip64 -j

The artifact is `build/libhrx/src/binding/hip/libamdhip64.so.7`. It
enumerates cards the way stock does; the device ordinal and the preload are
a pair, a wrong pair silently falls back to CPU.

Avalon side: Avalon main at `9caf3ee2b` plus the two commits on the
`hrx-readback-knob` branch of cshingle/Avalon - `05000bf0b` (the
`GGML_CUDA_HRX_GET_KERNEL` knob above) and `595304da4` (a byte-for-byte
readback test that runs under both runtimes). Built with `cmake -DGGML_HIP=ON`
(Release) against ROCm 7.2.4. The same llama-server binary serves both
columns of the table: the HRX column preloads the library above, the ROCm
column runs without it.

Launch config that reached the table's numbers:

    HIP_VISIBLE_DEVICES=0 \
    LD_PRELOAD=build/libhrx/src/binding/hip/libamdhip64.so.7 \
    HIP_ENABLE_DEFERRED_LOADING=0 \
    GGML_CUDA_MOE_CACHE_RESERVE_MB=1024 \
    GGML_CUDA_HRX_GET_KERNEL=1 \
    llama-server \
        -m Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf \
        --mmproj mmproj-F16.gguf --no-mmproj-offload --image-min-tokens 1024 \
        -c 262144 -b 32768 -ub 16384 -fa on -ctk q8_0 -ctv q4_0 \
        --jinja --metrics --parallel 1 \
        -md mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf \
        --spec-type ngram-simple,draft-mtp -ubd 256 -ctkd q8_0 -ctvd q8_0 \
        -cram 0

The choices that mattered on the 16 GiB card: `-ub 16384` (not the 32768 the
24 GiB card runs), `-cram 0` (host KV cache RAM competes with the hosted-MoE
expert pool on a card this size), and the readback knob above - a belt: it
costs nothing on a patched lib, and without the lib fix it is what keeps
prefill from losing 2.8 s to 8.8 s per prompt.

The gfx1030 blit kernel source is
`runtime/src/iree/hal/driver/amd/gpu/queue/builtin/blit_gfx1030.c`, next
to the `blit_gfx1030.inl` that embeds its result. The C is arch-neutral;
the gfx1030 part comes from the compile step documented in the `.inl`
header.


**[Documentation](https://rocm.github.io/hrx-system/loom/) ·
[Get the SDK](https://rocm.github.io/hrx-system/loom/getting-started/acquiring-loom/) ·
[Build from source](BUILDING.md)**

[Loom](loom/) is a language and compiler for native programs on CPUs, GPUs, and NPUs.
Its microsecond-scale JIT, runtime, and inference server fit in a megabyte-scale
SDK, with no LLVM or ROCm dependency.
[LibHRX](libhrx/) is a C API for graph-based heterogeneous compute with an optional
[HIP compatibility layer](libhrx/src/binding/hip/).

This repository contains the compiler, execution libraries, native AMD device
support, and `loom-serve`: an inference engine that hosts multiple models and
modalities together. The pieces can be embedded independently, from compiling
one program for an existing runtime to running a shared model server.

> [!TIP]
> **To run models or troubleshoot a model, start at [loom-dev](https://loom-fun.github.io/loom-dev/).**
> [Loom skills](https://github.com/loom-fun/loom-skills) help your agent set up,
> run, and adapt models; the [Loom docs](https://rocm.github.io/hrx-system/loom/)
> cover installation, serving, and authoring.
>
> `hrx-system` is the engineering repository for Loom's compiler, runtime, and tools.

<!-- Keep adjacent GitHub alerts as separate blockquotes. -->

> [!NOTE]
> This is a tech preview. Interfaces and target coverage are evolving; see the
> [target guide](https://rocm.github.io/hrx-system/loom/targets/) for current
> support. The project is not an official component of the ROCm stack.

<sub>This project has been engineered with the assistance of agents.</sub>

## How it fits together

Programs can be written in a [subset of C++](https://rocm.github.io/hrx-system/loom/getting-started/first-kernel/#write-the-same-kernel-in-cpp)
or directly in [Loom IR](https://rocm.github.io/hrx-system/loom/getting-started/first-kernel/#create-one-source-file).
Functions, kernels, command programs, and pipelines share a compiler that can
link and specialize them using shapes, configuration, and target capabilities.
The same compiler runs ahead of time or inside an application. Kernels compile
in microseconds to milliseconds, making specialization practical when the
application has the information it needs.

[Model packages](https://rocm.github.io/hrx-system/loom/serving/model-documents/)
bundle source or bytecode, weights, and a JSON descriptor. The model supplies its
implementation; Loom services provide execution, batching, residency, and
scheduling, with `loom-serve` adding HTTP endpoints and server controls. Models
can share a process and its resources, and implementations can be changed while
the server is running. Adding a model means supplying a program to the platform.

[![HRX architecture: Loom authoring forms and compiler, model services, compiler API, shared runtime, and CPU, AMD GPU, XDNA, and Vulkan execution paths.](docs/assets/loom-platform.svg)](docs/assets/loom-platform.svg)

The compiler emits ELF, HSACO, SPIR-V, WebAssembly, and other artifacts. An
application can load that output through its own runtime, or use the execution
libraries here. The shared HAL provides CPU execution, Vulkan execution, and
native AMD GPU and XDNA execution. Native AMD access uses `libamdf` and the OS
drivers; it does not require a ROCm SDK or ROCr installation. Vulkan uses the
system's Vulkan implementation.

These boundaries keep model behavior out of the compiler and hardware layers.
A new implementation can reuse the surrounding software, and an improvement to
the compiler or runtime can benefit the programs already using it. `libhrx` is
another client of the shared runtime, exposing a native HRX API and a HIP
compatibility binding. Loom's compiler and services use the runtime directly.

## Find your way around

| Package | What lives here |
| --- | --- |
| [Loom](loom/README.md) | Language, compiler, public compiler C API, tools, model execution, serving, and SDK packaging. Start here for Loom development. |
| [Shared runtime](runtime/README.md) | HAL, VM, CPU task system, asynchronous I/O, networking, storage, and tokenization. |
| [libamdf](libamdf/README.md) | Native AMD GPU and NPU access: device capabilities, memory backing, queues, and OS integration. |
| [libhrx](libhrx/README.md) | Native HRX API, HIP compatibility, conformance tests, and package installation. |
| [Hardware reference](docs/reference/amd/README.md) | AMD GPU and NPU programming contracts and execution mechanisms. |
| [Build tools](BUILDING.md) | Source setup, Bazel and CMake workflows, dependency configuration, tests, and embedding. |

The shared runtime grew from [IREE](https://github.com/iree-org/iree), which
explains the `iree/` source paths and API names. Its current contracts live beside
the implementation in this repository.

## Build on it

The [Loom library](https://github.com/ROCm/hrx-loom-library) is the home for
reusable model programs, kernels, and their tests. Community efforts such as
[loom-fun's models](https://huggingface.co/loom-fun) and
[authoring skills](https://github.com/loom-fun/loom-skills) show how that corpus
can grow independently of the compiler and server.

For changes to the core, start with [Building](BUILDING.md) and
[Contributing](CONTRIBUTING.md), then the README, headers, and tests nearest the
component you are changing. Model ports and experiments belong with their model
sources; fixes and capabilities that other programs can reuse belong in the
compiler, runtime, or shared libraries.

See [Security](SECURITY.md) for reporting vulnerabilities and
[LICENSE](LICENSE) for the Apache 2.0 license with LLVM exceptions. Individual
third-party components and assets retain their own license notices.
