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

### Status (2026-12-22)
- gfx1030 server boots and serves under HRX: chat and MTP speculative
  decode work, with measured parity against stock ROCm on matmul compute
  and copy bandwidth, prefill within 1% at 16k/33k/66k prompts (table
  below), and decode indistinguishable between the two runtimes.
- The ~3x prefill gap is found and worked around: the prompt-end readback
  burst is contiguous 3 MiB DeviceToHost copies queued on the compute
  stream, which run at ~30 MB/s under HRX against ~6 GB/s on stock. The
  consumer-side workaround (route those reads through a copy kernel) is
  measured; the DMA-path fix itself belongs upstream.

  Prefill, same binary and server config, HRX against stock ROCm
  (`GGML_CUDA_HRX_GET_KERNEL=1` on the HRX arm, no measurement instruments
  on either arm, one request at a time):

  | prompt tokens | stock | HRX, knob off | HRX, knob on | knob on vs stock |
  |---:|---:|---:|---:|---:|
  | 16,363 | 10,476 ms (n=12) | 13,300 ms (est.) | 10,553 ms (n=13) | +0.74 % (CI 0.10-1.38) |
  | 33,934 | 22,923 ms (n=2) | 31,546 ms | 22,991 ms (n=2) | +0.29 % (CI -0.40..+0.98) |
  | 68,993 | 45,044 ms (n=2) | ~53,900 ms (est.) | 45,476 ms (n=2) | +0.96 % (CI 0.19-1.74) |

  The 16k row pools three windows (two on an older base, one on `main`); the
  34k and 69k rows are from the older base only. Read it this way: the knob
  removes the stall (2.8 s at 16k, 8.6 s at 34k, 8.8 s at 69k), and what is
  left is a residual under 1.5%.

  Why a single run cannot settle the residual: HRX prompt time is tight
  (10,509-10,605 ms, sd 32 ms over 13 reps on three bases) while stock swings
  10,345-10,558 ms (2%) with the window it runs in. A stock run in a fast
  window makes the gap look like 1.7%; a stock run in a slow window makes it
  look like 0.3%. The pooled figure and its interval are the honest statement.
  Not measured since the knob landed: prompts under 8k, and 128k.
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
- Open upstream: the compute-stream D2H DMA cost above, and the gfx1030
  queue-class budget - the family exposes one indivisible execution
  resource, so the least-priority queue class is refused once other
  classes are held.
- Coverage added here: unaligned wide-access conformance tests in
  `libhrx/cts`, the SDMA 5.2.0 format and memory-site unit tests, and the
  `hip_transfer_stream_test` CTS; the CTS queue tier passes on gfx1030.

### Config that affects performance
The readback workaround is a knob in the consumer (the llama.cpp fork's ggml
CUDA/HIP backend), not in HRX:

- `GGML_CUDA_HRX_GET_KERNEL`: a D2H tensor read into a pinned host
  destination takes the copy-kernel route instead of the DMA when the
  process runs under the HRX runtime, because a D2H DMA queued on a busy
  compute stream runs at ~30 MB/s here against ~6 GB/s on stock (the Status
  table above). Default off in that fork; its RDNA2 launchers set it to 1.
  Set to `0` to force the DMA, e.g. to A/B a runtime-side fix. Inert under
  the stock runtime; a pageable destination takes the DMA either way;
  reads below the kernel's minimum fall to the DMA as well.
- The SDMA transfer-queue variant of the same read
  (`hipHRXStreamCreateTransfer`) was measured too: functional, no gain at
  16k/33k/66k prompts or at 512-token decode, so it was not adopted.

The real fix is runtime-side: a D2H DMA queued on a busy compute stream
should reach the rate it reaches on an idle one. When that lands, the
launchers can drop the knob.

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
