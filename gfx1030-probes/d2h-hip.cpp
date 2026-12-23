// D2H-on-busy-stream probe, server-faithful build: linked against stock ROCm, kernel launched
// with <<< >>>, so LD_PRELOAD of a libamdhip64 (stock or HRX) is the runtime under test - the
// same way the llama-server binary runs. Measures the marginal cost of one pinned copy enqueued
// behind busy work on the same stream: spin-kernel launches, memsets, or both mixed.
// burst/fill/server modes replay the prompt-end readback shape: 72 x 3 MiB pinned D2H queued
// back-to-back (the ggml readback burst), optionally with continuous pageable H2D fill traffic
// on a second stream (the MoE expert-pool fills) and a spin per copy (decode-step analog).
// sample modes add a second CPU thread hammering launches on a third stream, the HRX on-card
// sampling shape. env PRESSURE=mib allocates that much VRAM before the burst.
//
// usage: [LD_PRELOAD=lib] d2h-hip [ordinal] [busy-mib] [kernel|memset|mixed|burst|fill|server|sample|samplefill]
// env:   SPIN_US (default 3000) spin per launch; NLAUNCH (default 4) pending kernels
#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <hip/hip_runtime.h>

#define CK(expr)                                                            \
    do {                                                                    \
        hipError_t e_ = (expr);                                             \
        if (e_ != hipSuccess) {                                             \
            fprintf(stderr, "%s: hipError %d\n", #expr, (int)e_);           \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

__global__ void spin(long long cycles, float * out) {
    long long t0 = clock64();
    float a = threadIdx.x * 1.0001f;
    while (clock64() - t0 < cycles) {
#pragma unroll
        for (int i = 0; i < 256; i++) a = fmaf(a, 1.0000001f, 0.0013f);
    }
    if (a == 12345.678f) out[threadIdx.x] = a;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static size_t busy_bytes = 8ull * 1024 * (1 << 20);
static int busy_kind = 1;                       // 0 memset, 1 kernel, 2 mixed
static long long spin_cycles = 3000 * 2300;
static int nlaunch = 4;
static int backlog = 0;                         // pending small launches ahead of the copies
static float * spin_out = nullptr;

static void enqueue_spin(hipStream_t s) {
    for (int i = 0; i < nlaunch; i++) spin<<<256, 256, 0, s>>>(spin_cycles, spin_out);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) { fprintf(stderr, "spin launch: hipError %d\n", (int)e); exit(1); }
}

static void enqueue_busy(hipStream_t s, void * buf, size_t chunk) {
    if (busy_kind == 1) { enqueue_spin(s); return; }
    size_t i = 0;
    for (; i < busy_bytes; i += chunk) {
        if (busy_kind == 2 && (i / chunk) % 4 == 3) enqueue_spin(s);
        CK(hipMemsetAsync(buf, (int)(i & 0xff), chunk, s));
    }
    if (busy_kind == 2) enqueue_spin(s);
}

static void report(const char * kind, size_t size, double med_ms, double busy_ms, bool marginal) {
    double ms = marginal ? med_ms - busy_ms : med_ms;
    if (ms <= 0) ms = 0;
    printf("%-22s size=%7zu B  %s_ms=%9.3f  rate=%9.1f MB/s\n", kind, size,
           marginal ? "marginal" : "quiet   ", ms,
           ms > 0 ? (double)size / (1 << 20) / (ms / 1000.0) : 0.0);
}

typedef hipError_t (*CreateTransferFn)(hipStream_t *, unsigned);

// the prompt-end readback shape: N pinned D2H copies queued back-to-back on s.
// fill=continuous pageable H2D on a second stream; spin=a short kernel before each copy.
static void burst_shape(hipStream_t s, hipStream_t f, void * dsrc, void * pinned,
                        void * pageable, void * dfill, const char * label) {
    const int N = 72;
    const size_t csz = 3 * (1 << 20);
    std::vector<double> t;
    for (int r = 0; r < 3; r++) {
        double t0 = now_ms();
        if (f)
            for (int i = 0; i < 300; i++)
                hipMemcpyAsync((char *)dfill + (i % 2) * (4 << 20), pageable, 4 << 20,
                               hipMemcpyHostToDevice, f);
        if (backlog) {   // deep queue ahead of the copies, like the server backlog at prompt end
            for (int i = 0; i < backlog; i++) spin<<<1, 64, 0, s>>>(spin_cycles / 1000, spin_out);
            if (hipGetLastError() != hipSuccess) { fprintf(stderr, "backlog launch\n"); return; }
        }
        for (int k = 0; k < N; k++) {
            if (busy_kind == 3) spin<<<64, 256, 0, s>>>(spin_cycles / 10, spin_out);
            CK(hipMemcpyAsync((char *)pinned + k * csz, (char *)dsrc + csz, csz,
                              hipMemcpyDeviceToHost, s));
        }
        if (s) CK(hipStreamSynchronize(s)); else CK(hipDeviceSynchronize());
        t.push_back(now_ms() - t0);
        if (f) CK(hipStreamSynchronize(f));
    }
    double m = median(t);
    printf("%-22s burst=%d x %zu MiB  total=%9.1f ms  rate=%9.1f MB/s\n", label, N,
           csz >> 20, m, (double)N * csz / (1 << 20) / (m / 1000.0));
}

static std::atomic<bool> sampler_on{false};
static void sampler_loop(hipStream_t ss) {          // HRX on-card sampling shape: tiny kernels,
    while (sampler_on.load(std::memory_order_relaxed)) {   // one CPU thread hammering its own stream
        spin<<<1, 256, 0, ss>>>(spin_cycles / 100, spin_out);
        if (hipGetLastError() != hipSuccess) break;
    }
}

static std::atomic<bool> cpu_on{false};
static void cpu_spin() {                            // saturate the host like a serving server does
    volatile double x = 1.0;
    while (cpu_on.load(std::memory_order_relaxed))
        for (int i = 0; i < 10000; i++) x = x * 1.0000001 + 1e-9;
}

int main(int argc, char ** argv) {
    int ord = argc > 1 ? atoi(argv[1]) : 0;
    if (argc > 2) busy_bytes = (size_t)atoi(argv[2]) * (1 << 20);
    const char * mode = argc > 3 ? argv[3] : "kernel";
    int burst = 0;
    bool sampler = false;
    bool legacy = false;                        // burst on the legacy default stream (server's launch family)
    if (!strcmp(mode, "kernel")) busy_kind = 1;
    else if (!strcmp(mode, "memset")) busy_kind = 0;
    else if (!strcmp(mode, "mixed")) busy_kind = 2;
    else if (!strcmp(mode, "burst")) { burst = 1; busy_kind = 0; }
    else if (!strcmp(mode, "fill")) { burst = 2; busy_kind = 0; }
    else if (!strcmp(mode, "server")) { burst = 2; busy_kind = 3; }
    else if (!strcmp(mode, "sample")) { burst = 1; busy_kind = 0; sampler = true; }
    else if (!strcmp(mode, "samplefill")) { burst = 2; busy_kind = 0; sampler = true; }
    else if (!strcmp(mode, "legacy")) { burst = 1; busy_kind = 3; legacy = true; }
    else if (!strcmp(mode, "legacyfill")) { burst = 2; busy_kind = 3; legacy = true; }
    else { fprintf(stderr, "bad mode %s\n", mode); return 2; }
    if (const char * us = getenv("SPIN_US")) spin_cycles = atoll(us) * 2300;
    if (const char * n = getenv("NLAUNCH")) nlaunch = atoi(n);
    if (const char * b = getenv("BACKLOG")) backlog = atoi(b);

    CK(hipSetDevice(ord));
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, ord));
    printf("probe: device=%s (%s) busy=%.1f GiB mode=%s spin_us=%lld nlaunch=%d backlog=%d\n",
           prop.name, prop.gcnArchName, (double)busy_bytes / (1024.0 * (1 << 20)),
           mode, spin_cycles / 2300, nlaunch, backlog);

    hipStream_t s = nullptr;
    if (!legacy) CK(hipStreamCreate(&s));
    const size_t maxsz = 16 * (1 << 20), chunk = 64 * (1 << 20);
    const size_t off = chunk, devsz = chunk + maxsz;
    void *d1, *d2, *host;
    CK(hipMalloc(&d1, devsz)); CK(hipMalloc(&d2, devsz));
    CK(hipHostMalloc(&host, maxsz, 0)); CK(hipMalloc(&spin_out, 4096));
    CK(hipMemsetAsync(d1, 0x5a, devsz, s));
    if (s) CK(hipStreamSynchronize(s)); else CK(hipDeviceSynchronize());

    if (burst) {
        std::vector<std::thread> spinners;
        if (const char * c = getenv("CPULOAD")) {    // n host threads spinning, like the server at prompt end
            for (int i = 0; i < atoi(c); i++) spinners.emplace_back(cpu_spin);
            cpu_on = true;
        }
        void * pinned = nullptr;
        void * pageable = malloc(4 << 20);
        CK(hipHostMalloc(&pinned, 72 * 3 * (1 << 20), 0));
        hipStream_t fs = nullptr;
        if (burst == 2) CK(hipStreamCreate(&fs));
        hipStream_t ss = nullptr;
        std::thread sampler_thread;
        if (sampler) {
            CK(hipStreamCreate(&ss));
            sampler_on = true;
            sampler_thread = std::thread(sampler_loop, ss);
        }
        if (const char * p = getenv("PRESSURE")) {    // near-full VRAM like the running server
            void * big = nullptr;
            size_t bytes = (size_t)atoll(p) * (1 << 20);
            CK(hipMalloc(&big, bytes));
            CK(hipMemsetAsync(big, 0x7, bytes, s));
            if (s) CK(hipStreamSynchronize(s)); else CK(hipDeviceSynchronize());
            printf("pressure: %zu MiB allocated\n", bytes >> 20);
            burst_shape(s, fs, d1, pinned, pageable, d2, mode);
            hipFree(big);
        } else {
            burst_shape(s, fs, d1, pinned, pageable, d2, mode);
        }
        if (sampler) { sampler_on = false; sampler_thread.join(); hipStreamDestroy(ss); }
        cpu_on = false;
        for (auto & t : spinners) t.join();
        hipHostFree(pinned); free(pageable);
        if (fs) hipStreamDestroy(fs);
        hipFree(spin_out); hipFree(d1); hipFree(d2); hipHostFree(host);
        if (s) hipStreamDestroy(s);
        return 0;
    }

    const size_t sizes[] = {64 * 1024, 1 * (1 << 20), 3 * (1 << 20), 16 * (1 << 20)};
    const int reps = 3;
    for (size_t sz : sizes) {
        std::vector<double> q, b, both;
        for (int r = 0; r < reps; r++) {
            double t0 = now_ms();
            CK(hipMemcpyAsync(host, (char *)d1 + off, sz, hipMemcpyDeviceToHost, s));
            CK(hipStreamSynchronize(s));
            q.push_back(now_ms() - t0);
        }
        report("d2h quiet", sz, median(q), 0, false);
        for (int r = 0; r < reps; r++) {
            double t0 = now_ms();
            enqueue_busy(s, d2, chunk);
            CK(hipStreamSynchronize(s));
            b.push_back(now_ms() - t0);
            t0 = now_ms();
            enqueue_busy(s, d2, chunk);
            CK(hipMemcpyAsync(host, (char *)d1 + off, sz, hipMemcpyDeviceToHost, s));
            CK(hipStreamSynchronize(s));
            both.push_back(now_ms() - t0);
        }
        report("d2h behind busy", sz, median(both), median(b), true);
        printf("   (busy legs median %.1f ms)\n", median(b));

        if (sz > 3 * (1 << 20)) continue;
        for (int dir : {2, 4}) {                       // H2D, D2D
            b.clear(); both.clear();
            for (int r = 0; r < reps; r++) {
                double t0 = now_ms();
                enqueue_busy(s, dir == 4 ? d2 : d1, chunk);
                CK(hipStreamSynchronize(s));
                b.push_back(now_ms() - t0);
                t0 = now_ms();
                enqueue_busy(s, dir == 4 ? d2 : d1, chunk);
                if (dir == 2) CK(hipMemcpyAsync((char *)d1 + off, host, sz, hipMemcpyHostToDevice, s));
                else CK(hipMemcpyAsync((char *)d2 + off, (char *)d1 + off, sz, hipMemcpyDeviceToDevice, s));
                CK(hipStreamSynchronize(s));
                both.push_back(now_ms() - t0);
            }
            report(dir == 2 ? "h2d behind busy" : "d2d behind busy", sz, median(both), median(b), true);
        }
    }

    auto create_transfer = (CreateTransferFn)dlsym(RTLD_DEFAULT, "hipHRXStreamCreateTransfer");
    hipStream_t ts = nullptr;
    if (create_transfer && create_transfer(&ts, 0) == hipSuccess && ts) {
        std::vector<double> q, b, both;
        for (size_t sz : {3 * (1 << 20), 16 * (1 << 20)}) {
            q.clear(); b.clear(); both.clear();
            for (int r = 0; r < reps; r++) {
                double t0 = now_ms();
                CK(hipMemcpyAsync(host, (char *)d1 + off, sz, hipMemcpyDeviceToHost, ts));
                CK(hipStreamSynchronize(ts));
                q.push_back(now_ms() - t0);
                t0 = now_ms();
                enqueue_busy(s, d2, chunk);
                CK(hipMemcpyAsync(host, (char *)d1 + off, sz, hipMemcpyDeviceToHost, ts));
                CK(hipStreamSynchronize(s)); CK(hipStreamSynchronize(ts));
                both.push_back(now_ms() - t0);
                double t1 = now_ms();
                enqueue_busy(s, d2, chunk);
                CK(hipStreamSynchronize(s));
                b.push_back(now_ms() - t1);
            }
            report("d2h transfer quiet", sz, median(q), 0, false);
            report("d2h transfer vs busy", sz, median(both), median(b), true);
        }
        hipStreamDestroy(ts);
    } else {
        printf("transfer queue: hipHRXStreamCreateTransfer unavailable on this runtime\n");
    }

    hipFree(spin_out); hipFree(d1); hipFree(d2); hipHostFree(host); hipStreamDestroy(s);
    return 0;
}
