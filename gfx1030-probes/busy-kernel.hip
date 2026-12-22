#include <hip/hip_runtime.h>

// one-wave busy kernel: spins ~cycles GPU clock ticks, memory-light, so the stream carries
// compute-kernel work (the server's shape) rather than memset traffic.
extern "C" __global__ void spin(long long cycles, float * out) {
    long long t0 = clock64();
    float a = threadIdx.x * 1.0001f;
    while (clock64() - t0 < cycles) {
#pragma unroll
        for (int i = 0; i < 256; i++) a = fmaf(a, 1.0000001f, 0.0013f);
    }
    if (a == 12345.678f) out[threadIdx.x] = a;   // keeps a live
}
