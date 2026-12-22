// Reproduce the bounce-slot reuse stall found by the GAP=1 census (journal 9.83).
//
// The fork's staging path round-robins 4 pinned 16 MB slots; before reusing a slot it waits on
// that slot's done event, recorded on a stream created hipStreamDefault. Under HRX that stream
// may join legacy-stream serialization, and the wait rides the semaphore-poll path perf named.
// This replays the shape without a server: pinned host -> device copies through the mapping by
// kernel, one event per slot, reuse-after-wait, while a bandwidth-bound kernel runs on a compute
// stream. Variants: default vs nonblocking bounce stream, 4 vs 8 slots, event-query spin vs
// eventSynchronize.
//
//   usage: bounce-repro                       stock ROCm
//   usage: LD_PRELOAD=<libamdhip64 under test> bounce-repro
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>

static const size_t SLOT = 16ull << 20;

__global__ void copy_rows(const char4 * src, char4 * dst, size_t n4) {
  const size_t stride = (size_t) gridDim.x * blockDim.x;
  for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride)
    dst[i] = src[i];
}
__global__ void sumbw(const float4 * src, size_t n4, float * out) {
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  const size_t stride = (size_t) gridDim.x * blockDim.x;
  for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
    float4 v = src[i];
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  if (acc.x == 1234.5f) out[0] = acc.x + acc.y + acc.z + acc.w;
}

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static int cmp_d(const void * a, const void * b) {
  double x = *(const double *) a, y = *(const double *) b;
  return x < y ? -1 : x > y ? 1 : 0;
}

// one pass: ncopy fills of SLOT bytes round-robin over slots slots, waiting the slot's event
// before reuse the way the fork does (spin on query, else eventSynchronize).
// returns {wall ms, total wait ms, max single wait ms}
static void run_pass(char * pin, char4 * dev, int ncopy, int slots, hipStream_t bounce,
                     hipStream_t compute, hipEvent_t * done, int spin, double out[3]) {
  double t0 = now_ms(), wait_total = 0, wait_max = 0;
  const size_t n4 = SLOT / sizeof(char4);
  for (int c = 0; c < ncopy; c++) {
    int slot = c % slots;
    double w0 = now_ms();
    if (spin) {
      while (hipEventQuery(done[slot]) == hipErrorNotReady) {}
    } else {
      if (hipEventSynchronize(done[slot]) != hipSuccess) { out[0] = -1; return; }
    }
    double w = now_ms() - w0;
    wait_total += w;
    if (w > wait_max) wait_max = w;
    copy_rows<<<512, 256, 0, bounce>>>((const char4 *) pin, dev + (size_t) slot * n4, n4);
    if (hipGetLastError() != hipSuccess) { out[0] = -1; return; }
    if (hipEventRecord(done[slot], bounce) != hipSuccess) { out[0] = -1; return; }
  }
  if (hipStreamSynchronize(bounce) != hipSuccess) { out[0] = -1; return; }
  out[0] = now_ms() - t0;
  out[1] = wait_total;
  out[2] = wait_max;
}

int main(int argc, char ** argv) {
  int ncopy = 24, rounds = 5;
  if (argc > 1) ncopy = atoi(argv[1]);     // positional: fills rounds
  if (argc > 2) rounds = atoi(argv[2]);
  char * pin = nullptr;
  if (hipHostMalloc((void **) &pin, SLOT, hipHostMallocPortable | hipHostMallocCoherent) != hipSuccess) {
    printf("pin malloc failed\n"); return 2;
  }
  char4 * dev = nullptr;
  float4 * readbuf = nullptr;
  float * sink = nullptr;
  if (hipMalloc(&dev, 8 * SLOT) != hipSuccess || hipMalloc(&readbuf, 256ull << 20) != hipSuccess ||
      hipMalloc(&sink, 4096) != hipSuccess) { printf("dev malloc failed\n"); return 2; }
  hipMemset(pin, 0x5a, SLOT);
  hipMemset(readbuf, 0, 256ull << 20);
  hipDeviceSynchronize();

  hipStream_t compute = nullptr;
  if (hipStreamCreateWithFlags(&compute, hipStreamNonBlocking) != hipSuccess) { printf("compute stream failed\n"); return 2; }
  const size_t rn4 = (256ull << 20) / sizeof(float4);

  struct Var { const char * name; int slots; int flags; int spin; };
  Var vars[] = {
    {"4 slots, Default stream, spin",      4, hipStreamDefault,     1},
    {"4 slots, NonBlocking stream, spin",  4, hipStreamNonBlocking, 1},
    {"8 slots, Default stream, spin",      8, hipStreamDefault,     1},
    {"4 slots, Default stream, sync",      4, hipStreamDefault,     0},
  };

  // the hog runs on a separate compute stream for the whole pass, as a prefill does
  printf("fills=%d (16 MB each) rounds=%d  [hog kernel on a compute stream throughout]\n", ncopy, rounds);
  printf("%-34s %9s %9s %9s %9s\n", "variant", "wall ms", "GB/s", "wait ms", "waitmax");
  for (auto & v : vars) {
    hipStream_t bounce = nullptr;
    if (hipStreamCreateWithFlags(&bounce, v.flags) != hipSuccess) { printf("%-34s refused\n", v.name); continue; }
    hipEvent_t done[8];
    int ok = 1;
    for (int i = 0; i < v.slots; i++)
      if (hipEventCreateWithFlags(&done[i], hipEventDisableTiming) != hipSuccess) ok = 0;
    if (!ok) { printf("%-34s event create refused\n", v.name); hipStreamDestroy(bounce); continue; }
    double walls[64], wts[64], wmax[64];
    int got = 0;
    for (int r = 0; r < rounds && got < 64; r++) {
      sumbw<<<2048, 256, 0, compute>>>(readbuf, rn4, sink);   // start the hog first
      double o[3];
      run_pass(pin, dev, ncopy, v.slots, bounce, compute, done, v.spin, o);
      if (o[0] < 0) { printf("%-34s FAILED\n", v.name); ok = 0; break; }
      hipStreamSynchronize(compute);
      walls[got] = o[0]; wts[got] = o[1]; wmax[got] = o[2]; got++;
    }
    if (!ok) { hipStreamDestroy(bounce); continue; }
    qsort(walls, got, sizeof walls[0], cmp_d);
    qsort(wts, got, sizeof wts[0], cmp_d);
    qsort(wmax, got, sizeof wmax[0], cmp_d);
    printf("%-34s %9.1f %9.2f %9.1f %9.1f\n", v.name, walls[got / 2],
           (double) ncopy * SLOT / (walls[got / 2] * 1e6), wts[got / 2], wmax[got / 2]);
    for (int i = 0; i < v.slots; i++) hipEventDestroy(done[i]);
    hipStreamDestroy(bounce);
  }
  return 0;
}
