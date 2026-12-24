// unaligned dwordx4 correctness on gfx1030: copy 1 MB through
// global_load/store_dwordx4 inline asm at addresses misaligned by 0,1,4,8,12,
// verify every byte. Models the patched blit kernel's copy16 loop.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP FAIL %s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

__global__ void fill_byte(unsigned char * dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = (unsigned char)(i * 31 + 7);
}

__global__ void copy_d4_unaligned(const unsigned char * src, unsigned char * dst, int n16, int mis) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n16) return;
    const unsigned char * s = src + (size_t)i * 16 + mis;
    unsigned char * d = dst + (size_t)i * 16 + mis;
    __int128 v;
    // early-clobber keeps the 16B dest tuple disjoint from the addr tuple,
    // matching the compiled blit (load v[16:19], addr v[9:10]).
    asm volatile("global_load_dwordx4 %0, %1, off" : "=&v"(v) : "v"(s));
    // LLVM treats inline asm as opaque and emits no waitcnt for the load.
    asm volatile("s_waitcnt vmcnt(0)");
    asm volatile("global_store_dwordx4 %1, %0, off" : : "v"(v), "v"(d) : "memory");
}

int main() {
    const size_t SZ = 1 << 20;
    unsigned char *dsrc, *ddst;
    unsigned char *ref = (unsigned char *)malloc(SZ + 16);
    unsigned char *host = (unsigned char *)malloc(SZ + 16);
    CK(hipMalloc(&dsrc, SZ + 64));
    CK(hipMalloc(&ddst, SZ + 64));
    printf("dsrc=%p ddst=%p\n", (void *)dsrc, (void *)ddst);
    for (size_t i = 0; i < SZ + 16; i++) ref[i] = (unsigned char)(i * 31 + 7);
    CK(hipMemcpy(dsrc, ref, SZ + 16, hipMemcpyHostToDevice));

    // control: plain byte kernel writes the pattern into ddst, read back
    CK(hipMemset(ddst, 0, SZ + 64));
    fill_byte<<<(SZ + 255) / 256, 256>>>(ddst);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(host, ddst, SZ + 16, hipMemcpyDeviceToHost));
    int bad = 0;
    for (size_t j = 0; j < SZ; j++) if (host[j] != (unsigned char)(j * 31 + 7)) bad++;
    printf("control byte kernel: %s (%d differ)\n", bad ? "FAIL" : "PASS", bad);
    if (bad) return 1;

    int fails = 0;
    for (int mis : {0, 1, 4, 8, 12}) {
        CK(hipMemset(ddst, 0, SZ + 64));
        copy_d4_unaligned<<<(SZ / 16 + 255) / 256, 256>>>(dsrc, ddst, (int)(SZ / 16), mis);
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(host, ddst, SZ + 16, hipMemcpyDeviceToHost));
        int bad = 0, first = -1;
        // dst[j] carries src[j] for j in [mis, mis+SZ), zero elsewhere
        for (size_t j = 0; j < SZ + 16; j++) {
            unsigned char want = (j >= (size_t)mis && j < (size_t)mis + SZ)
                ? (unsigned char)(j * 31 + 7) : 0;
            if (host[j] != want) { bad++; if (first < 0) first = (int)j; }
        }
        printf("mis=%d: %s (%d bytes differ, first bad at %d)\n", mis, bad ? "FAIL" : "PASS", bad, first);
        if (bad) {
            printf("  want at %d: ", first);
            for (int j = first; j < first + 16; j++) printf("%02x ", (unsigned char)(j * 31 + 7));
            printf("\n  got  at %d: ", first);
            for (int j = first; j < first + 16 && j < (int)(SZ + 16); j++) printf("%02x ", host[j]);
            printf("\n");
        }
        fails += bad != 0;
    }
    printf("%s\n", fails ? "FAIL" : "PASS: unaligned dwordx4 correct on this card/runtime");
    return fails;
}
