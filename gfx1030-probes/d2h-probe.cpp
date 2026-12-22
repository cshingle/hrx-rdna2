// D2H-on-busy-stream probe: marginal cost of one pinned copy enqueued behind compute on the
// same stream, plus H2D/D2D and transfer-queue variants. dlopen-based so it runs against any
// libamdhip64 (stock, fork main, upstream) without linking it.
//
// usage: d2h-probe <libamdhip64.so> <device-ordinal> [busy-mib] [memset|kernel|mixed] [kernel.o]
// kernel mode queues compute-kernel launches (clock64 spin via hipModuleLoadData) instead of
// memsets; mixed interleaves both. env SPIN_US (default 3000) sets the spin per launch.
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef int hipError_t;
static const int kHtoD = 2, kDtoH = 3, kDtoD = 4;

typedef hipError_t (*InitFn)(unsigned);
typedef hipError_t (*SetDeviceFn)(int);
typedef hipError_t (*MemGetInfoFn)(size_t *, size_t *);
typedef hipError_t (*MallocFn)(void **, size_t);
typedef hipError_t (*FreeFn)(void *);
typedef hipError_t (*HostMallocFn)(void **, size_t, unsigned);
typedef hipError_t (*HostFreeFn)(void *);
typedef hipError_t (*MemsetAsyncFn)(void *, int, size_t, void *);
typedef hipError_t (*MemcpyAsyncFn)(void *, const void *, size_t, int, void *);
typedef hipError_t (*StreamCreateFn)(void **);
typedef hipError_t (*StreamDestroyFn)(void *);
typedef hipError_t (*StreamSyncFn)(void *);
typedef hipError_t (*CreateTransferFn)(void **, unsigned);
typedef hipError_t (*GetLastErrorFn)();
typedef hipError_t (*ModuleLoadFn)(void **, const void *);
typedef hipError_t (*ModuleGetFn)(void **, void *, const char *);
typedef hipError_t (*ModuleLaunchFn)(void *, unsigned, unsigned, unsigned,
                                     unsigned, unsigned, unsigned, unsigned,
                                     void *, void **, void **);

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Hip {
    void *lib = nullptr;
    InitFn init; SetDeviceFn set_device; MemGetInfoFn mem_get_info;
    MallocFn malloc; FreeFn free; HostMallocFn host_malloc; HostFreeFn host_free;
    MemsetAsyncFn memset_async; MemcpyAsyncFn memcpy_async;
    StreamCreateFn stream_create; StreamDestroyFn stream_destroy;
    StreamSyncFn stream_sync; CreateTransferFn create_transfer;
    GetLastErrorFn get_last_error;
    ModuleLoadFn module_load; ModuleGetFn module_get; ModuleLaunchFn module_launch;

    bool load(const char *path) {
        lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); return false; }
        auto sym = [&](const char *n) { return dlsym(lib, n); };
        init = (InitFn)sym("hipInit"); set_device = (SetDeviceFn)sym("hipSetDevice");
        mem_get_info = (MemGetInfoFn)sym("hipMemGetInfo"); malloc = (MallocFn)sym("hipMalloc");
        free = (FreeFn)sym("hipFree"); host_malloc = (HostMallocFn)sym("hipHostMalloc");
        host_free = (HostFreeFn)sym("hipHostFree");
        memset_async = (MemsetAsyncFn)sym("hipMemsetAsync");
        memcpy_async = (MemcpyAsyncFn)sym("hipMemcpyAsync");
        stream_create = (StreamCreateFn)sym("hipStreamCreate");
        stream_destroy = (StreamDestroyFn)sym("hipStreamDestroy");
        stream_sync = (StreamSyncFn)sym("hipStreamSynchronize");
        create_transfer = (CreateTransferFn)sym("hipHRXStreamCreateTransfer");
        get_last_error = (GetLastErrorFn)sym("hipGetLastError");
        module_load = (ModuleLoadFn)sym("hipModuleLoadData");
        module_get = (ModuleGetFn)sym("hipModuleGetFunction");
        module_launch = (ModuleLaunchFn)sym("hipModuleLaunchKernel");
        return init && set_device && malloc && host_malloc && memset_async && memcpy_async
            && stream_create && stream_sync;
    }
};

static Hip hip;
static const size_t kMiB = 1 << 20;
static size_t busy_bytes = 32ull * 1024 * kMiB;   // 32 GiB of memset traffic (~64 ms of busy), overridable
static int busy_kind = 0;                          // 0 memset, 1 kernel, 2 mixed
static void *g_spin_mod = nullptr, *g_spin_fn = nullptr, *g_spin_out = nullptr;
static long long g_spin_cycles = 3000 * 2300;      // ~3 ms at ~2.3 GHz, env SPIN_US overrides
static const unsigned kSpinLaunches = 4;           // pending kernels behind the copy at enqueue

static int check(const char *what, hipError_t e) {
    if (e == 0) return 0;
    fprintf(stderr, "%s: hipError %d (last=%d)\n", what, e,
            hip.get_last_error ? hip.get_last_error() : -999);
    return 1;
}

static int enqueue_spin(void *stream) {
    void *args[] = { &g_spin_cycles, &g_spin_out };
    for (unsigned i = 0; i < kSpinLaunches; i++)
        if (check("busy kernel launch", hip.module_launch(
                g_spin_fn, 256, 1, 1, 256, 1, 1, 0, stream, args, nullptr))) return 1;
    return 0;
}

// enqueue the busy shape on the stream: memsets, spin-kernel launches, or interleaved
static int enqueue_busy(void *stream, void *buf, size_t chunk) {
    if (busy_kind == 1) return enqueue_spin(stream);
    size_t i = 0;
    for (; i < busy_bytes; i += chunk) {
        if (busy_kind == 2 && (i / chunk) % 4 == 3 && enqueue_spin(stream)) return 1;
        if (check("busy memset", hip.memset_async(buf, (int)(i & 0xff), chunk, stream))) return 1;
    }
    if (busy_kind == 2 && g_spin_fn && enqueue_spin(stream)) return 1;
    return 0;
}

static void report(const char *kind, size_t size, double med_ms, double busy_ms, bool marginal) {
    double ms = marginal ? med_ms - busy_ms : med_ms;
    if (ms <= 0) ms = 0;
    printf("%-22s size=%7zu B  %s_ms=%9.3f  rate=%9.1f MB/s\n", kind, size,
           marginal ? "marginal" : "quiet   ", ms, ms > 0 ? (double)size / kMiB / (ms / 1000.0) : 0.0);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: d2h-probe <libamdhip64.so> <ordinal> [busy-mib] [memset|kernel|mixed] [kernel.o]\n"); return 2; }
    if (argc > 3) busy_bytes = (size_t)atoi(argv[3]) * kMiB;
    const char *mode = argc > 4 ? argv[4] : "memset";
    const char *kern = argc > 5 ? argv[5] : nullptr;
    if (!strcmp(mode, "kernel")) busy_kind = 1;
    else if (!strcmp(mode, "mixed")) busy_kind = 2;
    else if (strcmp(mode, "memset")) { fprintf(stderr, "bad mode %s\n", mode); return 2; }
    if (!hip.load(argv[1])) return 2;
    if (check("hipInit", hip.init(0))) return 1;
    if (check("hipSetDevice", hip.set_device(atoi(argv[2])))) return 1;
    if (busy_kind) {
        if (!kern || !hip.module_load || !hip.module_get || !hip.module_launch) {
            fprintf(stderr, "kernel busy needs a kernel.o and the module API\n"); return 2;
        }
        FILE *f = fopen(kern, "rb");
        if (!f) { fprintf(stderr, "open %s: failed\n", kern); return 2; }
        fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
        std::vector<char> img(len);
        if (fread(img.data(), 1, len, f) != (size_t)len) { fprintf(stderr, "read %s\n", kern); return 2; }
        fclose(f);
        if (check("hipModuleLoadData", hip.module_load(&g_spin_mod, img.data()))) return 1;
        if (check("hipModuleGetFunction", hip.module_get(&g_spin_fn, g_spin_mod, "spin"))) return 1;
        if (const char * us = getenv("SPIN_US")) g_spin_cycles = atoll(us) * 2300;
        if (check("spin out alloc", hip.malloc(&g_spin_out, 4096))) return 1;
    }
    size_t free_b = 0, total_b = 0;
    hip.mem_get_info(&free_b, &total_b);
    printf("probe: lib=%s ordinal=%s device total=%.0f MiB busy=%.1f GiB mode=%s spin_us=%lld\n",
           argv[1], argv[2], (double)total_b / kMiB, (double)busy_bytes / (1024.0 * kMiB),
           mode, g_spin_cycles / 2300);

    void *s = nullptr, *d1 = nullptr, *d2 = nullptr, *host = nullptr;
    if (check("stream", hip.stream_create(&s))) return 1;
    const size_t maxsz = 16 * kMiB;
    const size_t chunk = 64 * kMiB;                    // busy-memset chunk
    const size_t off = chunk;                          // copy src/dst live past the busy region
    const size_t devsz = chunk + maxsz;
    if (check("dev alloc", hip.malloc(&d1, devsz))) return 1;
    if (check("dev alloc", hip.malloc(&d2, devsz))) return 1;
    if (check("host alloc", hip.host_malloc(&host, maxsz, 0))) return 1;
    hip.memset_async(d1, 0x5a, devsz, s);
    hip.stream_sync(s);

    const size_t sizes[] = {64 * 1024, 1 * kMiB, 3 * kMiB, 16 * kMiB};
    const int reps = 3;

    for (size_t sz : sizes) {
        std::vector<double> q, b, both;
        for (int r = 0; r < reps; r++) {
            double t0 = now_ms();
            hip.memcpy_async(host, (char *)d1 + off, sz, kDtoH, s);
            hip.stream_sync(s);
            q.push_back(now_ms() - t0);
        }
        report("d2h quiet", sz, median(q), 0, false);
        for (int r = 0; r < reps; r++) {
            double t0 = now_ms();
            enqueue_busy(s, d2, chunk);
            hip.stream_sync(s);
            b.push_back(now_ms() - t0);
            t0 = now_ms();
            enqueue_busy(s, d2, chunk);
            hip.memcpy_async(host, (char *)d1 + off, sz, kDtoH, s);
            hip.stream_sync(s);
            both.push_back(now_ms() - t0);
        }
        double busy = median(b);
        report("d2h behind busy", sz, median(both), busy, true);
        printf("   (busy legs median %.1f ms)\n", busy);

        if (sz > 3 * kMiB) continue;
        // H2D and D2D behind the same busy shape
        for (const auto &c : {std::pair{"h2d behind busy", kHtoD}, std::pair{"d2d behind busy", kDtoD}}) {
            b.clear(); both.clear();
            for (int r = 0; r < reps; r++) {
                double t0 = now_ms();
                enqueue_busy(s, (c.second == kDtoD) ? d2 : d1, chunk);
                hip.stream_sync(s);
                b.push_back(now_ms() - t0);
                t0 = now_ms();
                enqueue_busy(s, (c.second == kDtoD) ? d2 : d1, chunk);
                if (c.second == kHtoD) hip.memcpy_async((char *)d1 + off, host, sz, kHtoD, s);
                else hip.memcpy_async((char *)d2 + off, (char *)d1 + off, sz, kDtoD, s);
                hip.stream_sync(s);
                both.push_back(now_ms() - t0);
            }
            report(c.first, sz, median(both), median(b), true);
        }
    }

    void *ts = nullptr;
    if (hip.create_transfer && hip.create_transfer(&ts, 0) == 0 && ts) {
        std::vector<double> q, b, both;
        for (size_t sz : {3 * kMiB, 16 * kMiB}) {
            q.clear(); b.clear(); both.clear();
            for (int r = 0; r < reps; r++) {
                double t0 = now_ms();
                hip.memcpy_async(host, (char *)d1 + off, sz, kDtoH, ts);
                hip.stream_sync(ts);
                q.push_back(now_ms() - t0);
                t0 = now_ms();
                enqueue_busy(s, d2, chunk);                       // compute legs on the compute stream,
                hip.memcpy_async(host, (char *)d1 + off, sz, kDtoH, ts);  // copy on the transfer queue
                hip.stream_sync(s); hip.stream_sync(ts);
                both.push_back(now_ms() - t0);
                double t1 = now_ms();
                enqueue_busy(s, d2, chunk);
                hip.stream_sync(s);
                b.push_back(now_ms() - t1);
            }
            report("d2h transfer quiet", sz, median(q), 0, false);
            report("d2h transfer vs busy", sz, median(both), median(b), true);
        }
        hip.stream_destroy(ts);
    } else {
        printf("transfer queue: hipHRXStreamCreateTransfer unavailable on this lib/device\n");
    }

    hip.free(d1); hip.free(d2); hip.host_free(host); hip.stream_destroy(s);
    return 0;
}
