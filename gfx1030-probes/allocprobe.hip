// Where does a HIP allocation's time go? HRX costs ~166 us per alloc/free of any
// size under 8 MB while stock costs 0.7-2.3 us (9.51), which matches the fixed
// per-request cost the prefill curve fits. This splits malloc from free and
// compares plain allocation against stream-ordered pools, which is what a server
// path uses per layer.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <vector>

#define CK(x)                                                                \
  do {                                                                       \
    hipError_t e_ = (x);                                                      \
    if (e_ != hipSuccess) {                                                   \
      printf("FAIL %s @%d: %s\n", #x, __LINE__, hipGetErrorString(e_));       \
      return 1;                                                              \
    }                                                                        \
  } while (0)

static double now_us() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
  CK(hipInit(0));
  hipDeviceProp_t prop;
  CK(hipGetDeviceProperties(&prop, 0));
  printf("device 0: %s\n", prop.name);

  hipStream_t stream;
  CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

  for (size_t sz : {size_t(4096), size_t(262144)}) {
    const int n = 200;

    // malloc alone: keep every pointer, free in one go at the end.
    std::vector<void *> held;
    double t0 = now_us();
    for (int i = 0; i < n; i++) {
      void *d = NULL;
      CK(hipMalloc(&d, sz));
      held.push_back(d);
    }
    printf("  malloc %8zu B          : %8.1f us/op\n", sz, (now_us() - t0) / n);

    t0 = now_us();
    for (void *d : held) CK(hipFree(d));
    printf("  free   %8zu B          : %8.1f us/op (%d live blocks returned)\n", sz,
           (now_us() - t0) / n, n);
    held.clear();
    CK(hipDeviceSynchronize());

    // Same size repeated: stock should hit a cache, HRX shows the flat cost.
    t0 = now_us();
    for (int i = 0; i < n; i++) {
      void *d = NULL;
      CK(hipMalloc(&d, sz));
      CK(hipFree(d));
    }
    printf("  malloc+free %8zu B     : %8.1f us/op\n", sz, (now_us() - t0) / n);

    // Stream-ordered pools: llama.cpp's CUDA/ROCm backend allocates scratch this way.
    void *probe = NULL;
    hipError_t e = hipMallocAsync(&probe, sz, stream);
    if (e != hipSuccess) {
      printf("  mallocAsync %8zu B      : unsupported (%s)\n", sz, hipGetErrorString(e));
      continue;
    }
    CK(hipFreeAsync(probe, stream));
    CK(hipStreamSynchronize(stream));

    t0 = now_us();
    for (int i = 0; i < n; i++) {
      void *d = NULL;
      CK(hipMallocAsync(&d, sz, stream));
      CK(hipFreeAsync(d, stream));
    }
    CK(hipStreamSynchronize(stream));
    printf("  mallocAsync+FreeAsync   : %8.1f us/op\n", (now_us() - t0) / n);

    // Pinned host allocation, which the MoE host-ring path uses per slot.
    t0 = now_us();
    for (int i = 0; i < 50; i++) {
      void *h = NULL;
      CK(hipHostMalloc(&h, sz, 0));
      CK(hipHostFree(h));
    }
    printf("  HostMalloc+Free %8zu B : %8.1f us/op\n", sz, (now_us() - t0) / 50);
  }

  CK(hipStreamDestroy(stream));
  return 0;
}
