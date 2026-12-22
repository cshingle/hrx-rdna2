// Test battery for the runtime API surface Avalon queries at boot.
// Each check prints PASS/FAIL/INFO; run it under each runtime (stock, HRX
// 1213, HRX 1219) and diff the columns. The 6900 server OOM was caused by
// two of these queries (a constant hipMemGetInfo and the queue placement
// limit vs KFD num_cp_queues), so this pins the semantics per runtime.
// Build: hipcc -O2 -mcpu=gfx1030 -mcpu=gfx1100 apisurface.cu -o apisurface
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>

__global__ void tiny_kernel(float* x) { if (x) x[0] = 1.f; }
__global__ void smem_kernel(float* x) { extern __shared__ char sm[]; sm[0] = 1; if (x) x[0] = sm[0]; }

static int g_pass = 0, g_fail = 0;
static char buf[256];

static void check(bool ok, const char* what) {
    printf("%-4s %-28s %s\n", ok ? "PASS" : "FAIL", what, buf);
    ok ? ++g_pass : ++g_fail;
}
static void info(const char* what) { printf("INFO %-28s %s\n", what, buf); }
static void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) { snprintf(buf, sizeof buf, "error: %s", hipGetErrorString(e)); check(false, what); }
}

int main() {
    // A. device enumeration + properties (ggml_cuda_info: 8x cudaGetDeviceProperties)
    int n = 0;
    ck(hipGetDeviceCount(&n), "device_count");
    snprintf(buf, sizeof buf, "count=%d", n); info("device_count");
    hipDeviceProp_t p;
    ck(hipGetDeviceProperties(&p, 0), "getDeviceProperties");
    snprintf(buf, sizeof buf, "nsm=%d total=%zuMB gfx=%d.%d",
             p.multiProcessorCount, p.totalGlobalMem >> 20, p.major, p.minor);
    info("device_props");
    snprintf(buf, sizeof buf, "nsm=%d", p.multiProcessorCount); check(p.multiProcessorCount > 0, "prop.nsm>0");
    snprintf(buf, sizeof buf, "maxThreadsPerSM=%d", p.maxThreadsPerMultiProcessor);
    check(p.maxThreadsPerMultiProcessor > 0, "prop.maxThreadsPerSM");
    snprintf(buf, sizeof buf, "regsPerSM=%d", p.regsPerMultiprocessor); check(p.regsPerMultiprocessor > 0, "prop.regsPerSM");
    snprintf(buf, sizeof buf, "smemPerSM=%zu", p.sharedMemPerMultiprocessor);
    check(p.sharedMemPerMultiprocessor > 0, "prop.smemPerSM");
    snprintf(buf, sizeof buf, "clockMHz=%d memClockMHz=%d memBusWidth=%d", p.clockRate / 1000,
             p.memoryClockRate / 1000, p.memoryBusWidth);
    check(p.clockRate > 0 && p.memoryClockRate > 0, "prop.clock/memClock");

    // B. attributes (cudaDeviceGetAttribute x4)
    int v = 0;
    ck(hipDeviceGetAttribute(&v, hipDeviceAttributeMaxThreadsPerMultiProcessor, 0), "attr.maxThreadsPerSM");
    check(v > 0, "attr.maxThreadsPerSM.val");
    v = 0;
    ck(hipDeviceGetAttribute(&v, hipDeviceAttributeWarpSize, 0), "attr.warpSize");
    snprintf(buf, sizeof buf, "warpSize=%d", v); check(v == 32, "attr.warpSize=32");
    v = 0;
    ck(hipDeviceGetAttribute(&v, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, 0), "attr.smemPerSM");
    check(v > 0, "attr.smemPerSM.val");

    // C. occupancy (cudaOccupancyMaxActiveBlocksPerMultiprocessor x5; the FA
    // path asserts max_blocks_per_sm > 0: the RDNA2 FA occupancy crash class)
    int occ = 0;
    ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, tiny_kernel, 256, 0), "occupancy.tiny");
    snprintf(buf, sizeof buf, "blocksPerSM=%d", occ); check(occ > 0, "occupancy.tiny>0");
    occ = 0;
    ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, smem_kernel, 512, 49152), "occupancy.smem48K");
    snprintf(buf, sizeof buf, "blocksPerSM=%d", occ); check(occ > 0, "occupancy.smem48K>0");

    // D. stream priority range (cudaDeviceGetStreamPriorityRange x4)
    int least = 0, greatest = 0;
    ck(hipDeviceGetStreamPriorityRange(&least, &greatest), "streamPrioRange");
    snprintf(buf, sizeof buf, "greatest=%d least=%d", greatest, least);
    check(greatest <= least, "streamPrio sane");

    // E. hipMemGetInfo tracks allocations (cudaMemGetInfo x5; the fit sizes
    // the MoE pool from this: a constant "free" makes the fit over-plan)
    size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
    ck(hipMemGetInfo(&f0, &t0), "memGetInfo.pre");
    void* a = nullptr;
    hipError_t me = hipMalloc(&a, 512ull << 20);
    if (me == hipSuccess) {
        ck(hipMemGetInfo(&f1, &t1), "memGetInfo.post");
        long long drop = (long long)((f0 - f1) >> 20);
        snprintf(buf, sizeof buf, "free0=%zuMB free1=%zuMB drop=%lldMB", f0 >> 20, f1 >> 20, drop);
        check(drop >= 480, "memGetInfo.tracks_alloc");
        hipFree(a);
    } else {
        snprintf(buf, sizeof buf, "hipMalloc(512MB): %s", hipGetErrorString(me)); check(false, "memGetInfo.alloc");
    }

    // F. queue class capacity vs KFD num_cp_queues: create streams of
    // rotating classes (greatest/least/plain) until the runtime refuses;
    // then destroy all and create one again (slots must free on destroy).
    hipStream_t s[32];
    int made = 0, refused = 0;
    const char* first_err = nullptr;
    for (int i = 0; i < 24 && made < 32; ++i) {
        hipError_t e;
        if (i % 3 == 2) e = hipStreamCreateWithFlags(&s[made], hipStreamNonBlocking);
        else e = hipStreamCreateWithPriority(&s[made], hipStreamNonBlocking, i % 3 == 0 ? greatest : least);
        if (e == hipSuccess) ++made;
        else { if (!first_err) first_err = hipGetErrorString(e); ++refused; }
    }
    snprintf(buf, sizeof buf, "streams_ok=%d refused=%d first_err=%s", made, refused, first_err ? first_err : "none");
    info("queue_class_capacity");
    for (int i = 0; i < made; ++i) hipStreamDestroy(s[i]);
    hipStream_t again = nullptr;
    hipError_t e2 = hipStreamCreateWithPriority(&again, hipStreamNonBlocking, greatest);
    ck(e2, "queue_slot_freed_after_destroy");
    if (e2 == hipSuccess) hipStreamDestroy(again);

    // G. KFD sysfs queue counts (the placement-limit question: pool
    // maximum_queue_count should reflect these). A GPU node reporting zero
    // queue capability is a FAIL, not an INFO: the fit and the queue pool
    // consume these values silently. CPU nodes (gfx==0) are skipped - that
    // is what node 0's all-zero row is; the gfx filter must stay strict.
    int gpu_nodes = 0;
    for (int node = 0; node < 8; ++node) {
        char path[128];
        snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%d/properties", node);
        std::ifstream f(path);
        if (!f.is_open()) continue;
        std::string k;
        long long gfx = -1, cp = -1, sdma = -1, gws = -1, simd = -1, waves = -1, lds = -1, wf = -1;
        while (f >> k) { long long val = 0; f >> val;
            if (k == "gfx_target_version") gfx = val;
            else if (k == "num_cp_queues") cp = val;
            else if (k == "num_sdma_queues_per_engine") sdma = val;
            else if (k == "num_gws") gws = val;
            else if (k == "simd_count") simd = val;
            else if (k == "max_waves_per_simd") waves = val;
            else if (k == "lds_size_in_kb") lds = val;
            else if (k == "wave_front_size") wf = val;
        }
        if (gfx <= 0) continue;
        ++gpu_nodes;
        snprintf(buf, sizeof buf, "node=%d gfx=%lld cp_queues=%lld sdma_q/eng=%lld gws=%lld", node, gfx, cp, sdma, gws);
        info("kfd_sysfs");
        snprintf(buf, sizeof buf, "node=%d num_cp_queues=%lld", node, cp);
        check(cp > 0, "kfd.cp_queues>0");
        snprintf(buf, sizeof buf, "node=%d num_sdma_queues_per_engine=%lld", node, sdma);
        check(sdma > 0, "kfd.sdma_queues>0");
        snprintf(buf, sizeof buf, "node=%d num_gws=%lld", node, gws);
        check(gws > 0, "kfd.gws>0");
        snprintf(buf, sizeof buf, "node=%d simd=%lld waves=%lld lds_kb=%lld wf=%lld", node, simd, waves, lds, wf);
        check(simd > 0 && waves > 0 && lds > 0 && wf > 0, "kfd.simd/waves/lds/wf");
    }
    snprintf(buf, sizeof buf, "gpu_nodes=%d hip_devices=%d", gpu_nodes, n);
    check(gpu_nodes >= 1 && n <= gpu_nodes, "kfd.enumeration_consistent");

    // H. HRX capability symbols the fork dlsym's (1213 has Transfer, 1219
    // does not: the dlsym fallback changes copy-stream behavior)
    snprintf(buf, sizeof buf, "%s", dlsym(RTLD_DEFAULT, "hipHRXSetDeviceEventSink") ? "present" : "absent");
    info("hrx.event_sink");
    snprintf(buf, sizeof buf, "%s", dlsym(RTLD_DEFAULT, "hipHRXStreamCreateTransfer") ? "present" : "absent");
    info("hrx.stream_create_transfer");

    // I. misc queries Avalon hits (PCI bus id, peer, stack limit roundtrip)
    char bus[64] = {};
    ck(hipDeviceGetPCIBusId(bus, 64, 0), "pciBusId");
    info("pci_bus");
    int can = -1;
    if (n > 1) { ck(hipDeviceCanAccessPeer(&can, 0, 1), "canAccessPeer"); snprintf(buf, sizeof buf, "can=%d", can); info("canAccessPeer"); }
    size_t stack = 0;
    ck(hipDeviceGetLimit(&stack, hipLimitStackSize), "stackSize");
    snprintf(buf, sizeof buf, "stackSize=%zu", stack); info("stackSize");
    ck(hipDeviceSetLimit(hipLimitStackSize, stack), "stackSize.set");

    // J. grid-dimension admission vs reported maxGridSize. Avalon fused
    // kernels launch grid.y = n_tokens (e.g. 65536); HRX 1219 clamps y/z to
    // 65535 (report item 2). The conformance property: admission must agree
    // with the reported maximum, and the y=65536 verdict is recorded so the
    // divergence surfaces per runtime instead of via a server crash.
    int gy_max = p.maxGridSize[1];
    snprintf(buf, sizeof buf, "maxGridSize y=%d z=%d", p.maxGridSize[1],
             p.maxGridSize[2]);
    info("grid.maxReported");
    if (gy_max > 0 && gy_max <= (1 << 24)) {
        hipLaunchKernelGGL(tiny_kernel, dim3(1, gy_max, 1), dim3(256), 0, 0,
                           nullptr);
        hipError_t at_max = hipGetLastError();
        hipError_t at_max_sync =
            (at_max == hipSuccess) ? hipDeviceSynchronize() : at_max;
        snprintf(buf, sizeof buf, "launch y=%d: %s", gy_max,
                 hipGetErrorString(at_max_sync));
        check(at_max_sync == hipSuccess, "grid.admit_at_reported_max");
        hipLaunchKernelGGL(tiny_kernel, dim3(1, gy_max + 1, 1), dim3(256), 0, 0,
                           nullptr);
        hipError_t over = hipGetLastError();
        hipError_t over_sync =
            (over == hipSuccess) ? hipDeviceSynchronize() : over;
        (void)hipGetLastError();  // clear the expected sticky refusal
        snprintf(buf, sizeof buf, "launch y=%d: %s", gy_max + 1,
                 hipGetErrorString(over_sync));
        check(over_sync != hipSuccess, "grid.refuse_above_reported_max");
    }
    hipLaunchKernelGGL(tiny_kernel, dim3(1, 65536, 1), dim3(256), 0, 0,
                       nullptr);
    hipError_t y65536 = hipGetLastError();
    hipError_t y65536_sync =
        (y65536 == hipSuccess) ? hipDeviceSynchronize() : y65536;
    (void)hipGetLastError();
    snprintf(buf, sizeof buf, "y=65536: %s", hipGetErrorString(y65536_sync));
    info("grid.y65536");  // Avalon fused case: accepted on stock/1213,
                          // refused by 1219 (divergence witness, INFO)

    printf("RESULT pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
