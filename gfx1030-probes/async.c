// Isolate which copy condition returns hipErrorNotSupported under HRX on
// gfx1030: stream kind, host pinnedness, direction, async mode.
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <string.h>

static void run(const char* label, hipError_t rc) {
  printf("%-46s rc=%d\n", label, (int)rc);
}

int main(void) {
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, 0) != hipSuccess) { fprintf(stderr, "no device\n"); return 2; }
  printf("device: %s (%s)\n", prop.name, prop.gcnArchName);
  if (strstr(prop.gcnArchName, "gfx10") == NULL &&
      strstr(prop.gcnArchName, "gfx11") == NULL) { fprintf(stderr, "wrong card\n"); return 2; }

  const size_t N = 65536;
  void* dev = NULL;
  void* dev2 = NULL;
  if (hipMalloc(&dev, N) != hipSuccess || hipMalloc(&dev2, N) != hipSuccess) {
    fprintf(stderr, "malloc fail\n"); return 2;
  }
  char* pageable = malloc(N);
  memset(pageable, 0x11, N);
  printf("pageable=%p dev=%p dev2=%p\n", (void*)pageable, dev, dev2);
  char* pinned = NULL;
  if (hipHostMalloc((void**)&pinned, N, 0) != hipSuccess) { fprintf(stderr, "host malloc fail\n"); return 2; }
  hipStream_t st = NULL;
  hipError_t rc = hipStreamCreate(&st);
  run("stream-create", rc);

  // sync baseline (proven by matrix.c) - confirm still fine
  run("sync hipMemcpy legacy H2D pageable",
      hipMemcpy(dev, pageable, N, hipMemcpyHostToDevice));
  // async on legacy stream, then verify the bytes really landed
  rc = hipMemcpyAsync(dev, pageable, N, hipMemcpyHostToDevice, hipStreamLegacy);
  run("async H2D pageable on legacy stream", rc);
  if (rc == hipSuccess) {
    hipDeviceSynchronize();
    char* back = malloc(N);
    rc = hipMemcpyAsync(dev2, dev, N, hipMemcpyDeviceToDevice, st);
    run("async D2D verify-leg", rc);
    hipStreamSynchronize(st);
    hipMemcpy(back, dev2, N, hipMemcpyDeviceToHost);
    printf("async H2D+D2D data: %s\n",
           memcmp(back, pageable, N) == 0 ? "MATCH" : "MISMATCH");
    free(back);
  }
  // async on created stream, pageable
  rc = hipMemcpyAsync(dev, pageable, N, hipMemcpyHostToDevice, st);
  run("async H2D pageable on created stream", rc);
  if (rc == hipSuccess) run("  sync created stream", hipStreamSynchronize(st));
  // async on created stream, pinned
  rc = hipMemcpyAsync(dev, pinned, N, hipMemcpyHostToDevice, st);
  run("async H2D pinned   on created stream", rc);
  if (rc == hipSuccess) run("  sync created stream", hipStreamSynchronize(st));
  // WithStream sync-mode on created stream
  run("WithStream H2D pageable created stream",
      hipMemcpyWithStream(dev, pageable, N, hipMemcpyHostToDevice, st));
  // sync-mode copy but on the created stream (isolates stream vs async mode)
  run("async H2D pageable created stream 2nd",
      hipMemcpyAsync(dev, pageable, N, hipMemcpyHostToDevice, st));
  // D2H direction
  rc = hipMemcpyAsync(pageable, dev, N, hipMemcpyDeviceToHost, st);
  run("async D2H pageable created stream", rc);
  if (rc == hipSuccess) run("  sync created stream", hipStreamSynchronize(st));
  // memset async
  rc = hipMemsetAsync(dev, 0x22, N, st);
  run("async memset created stream", rc);
  if (rc == hipSuccess) run("  sync created stream", hipStreamSynchronize(st));
  // D2D async
  rc = hipMemcpyAsync(dev2, dev, N, hipMemcpyDeviceToDevice, st);
  run("async D2D created stream", rc);
  if (rc == hipSuccess) run("  sync created stream", hipStreamSynchronize(st));

  // card alive: sync fill + readback
  rc = hipMemset(dev, 0x5c, N);
  char host[8];
  hipMemcpy(host, dev, 8, hipMemcpyDeviceToHost);
  hipDeviceSynchronize();
  printf("post-probe alive rc=%d first=0x%02x\n", (int)rc, (unsigned char)host[0]);
  return (rc == hipSuccess && (unsigned char)host[0] == 0x5c) ? 0 : 1;
}
