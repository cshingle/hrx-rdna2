// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

// Wide accesses at unaligned addresses must be exact on every queue.
// A queue created without the memory policy keeps alignment mode DEFAULT,
// which truncates a wide access address to addr & ~(min(W, 4) - 1); every
// width x offset cell below must still copy byte-exact (see
// unaligned_wide_access_kernel.hip). Host-backed and device-backed
// destinations both run: queue placement governs both.

#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "binding/hip/api.h"
#include "iree/testing/gtest.h"
#include "libhrx/cts/core/amdgpu_hip_unaligned_wide_access_test_data.hpp"

namespace {

constexpr size_t kBufferSize = 2048;
constexpr unsigned int kLaneCount = 32;
constexpr unsigned int kLaneStride = 32;

const char* CandidateLibPath() {
  if (const char* environment_path = std::getenv("HRX_TEST_LIBAMDHIP64");
      environment_path && *environment_path != '\0') {
    return environment_path;
  }
  return "libamdhip64.so";
}

bool HasConfiguredCandidateLib() {
  const char* environment_path = std::getenv("HRX_TEST_LIBAMDHIP64");
  return environment_path && *environment_path != '\0';
}

template <typename T>
T ResolveHipSymbol(void* library, const char* name) {
  return reinterpret_cast<T>(dlsym(library, name));
}

using HipInitFn = hipError_t (*)(unsigned int flags);
using HipGetDeviceFn = hipError_t (*)(int* device);
using HipGetDevicePropertiesR0600Fn =
    hipError_t (*)(hipDeviceProp_t* properties, int device);
using HipModuleLoadDataFn = hipError_t (*)(hipModule_t* module,
                                           const void* image);
using HipModuleUnloadFn = hipError_t (*)(hipModule_t module);
using HipModuleGetFunctionFn = hipError_t (*)(hipFunction_t* function,
                                              hipModule_t module,
                                              const char* name);
using HipModuleLaunchKernelFn = hipError_t (*)(
    hipFunction_t function, unsigned int grid_dim_x, unsigned int grid_dim_y,
    unsigned int grid_dim_z, unsigned int block_dim_x, unsigned int block_dim_y,
    unsigned int block_dim_z, unsigned int shared_memory_bytes,
    hipStream_t stream, void** arguments, void** extra);
using HipMallocFn = hipError_t (*)(hipDeviceptr_t* pointer, size_t size);
using HipFreeFn = hipError_t (*)(hipDeviceptr_t pointer);
using HipHostMallocFn = hipError_t (*)(void** pointer, size_t size,
                                       unsigned int flags);
using HipHostFreeFn = hipError_t (*)(void* pointer);
using HipMemcpyFn = hipError_t (*)(void* target, const void* source,
                                   size_t size, hipMemcpyKind kind);
using HipDeviceSynchronizeFn = hipError_t (*)(void);
using HipStreamCreateFn = hipError_t (*)(hipStream_t* stream);
using HipStreamDestroyFn = hipError_t (*)(hipStream_t stream);

class HipUnalignedWideAccessTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!HasConfiguredCandidateLib()) {
      GTEST_SKIP() << "HRX_TEST_LIBAMDHIP64 is not configured";
    }
    library_ = dlopen(CandidateLibPath(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(library_, nullptr) << dlerror();
    init_ = ResolveHipSymbol<HipInitFn>(library_, "hipInit");
    get_device_ = ResolveHipSymbol<HipGetDeviceFn>(library_, "hipGetDevice");
    get_properties_ =
        ResolveHipSymbol<HipGetDevicePropertiesR0600Fn>(
            library_, "hipGetDevicePropertiesR0600");
    module_load_data_ =
        ResolveHipSymbol<HipModuleLoadDataFn>(library_, "hipModuleLoadData");
    module_unload_ =
        ResolveHipSymbol<HipModuleUnloadFn>(library_, "hipModuleUnload");
    module_get_function_ =
        ResolveHipSymbol<HipModuleGetFunctionFn>(library_,
                                                 "hipModuleGetFunction");
    launch_ = ResolveHipSymbol<HipModuleLaunchKernelFn>(
        library_, "hipModuleLaunchKernel");
    malloc_ = ResolveHipSymbol<HipMallocFn>(library_, "hipMalloc");
    free_ = ResolveHipSymbol<HipFreeFn>(library_, "hipFree");
    host_malloc_ = ResolveHipSymbol<HipHostMallocFn>(library_, "hipHostMalloc");
    host_free_ = ResolveHipSymbol<HipHostFreeFn>(library_, "hipHostFree");
    memcpy_ = ResolveHipSymbol<HipMemcpyFn>(library_, "hipMemcpy");
    synchronize_ =
        ResolveHipSymbol<HipDeviceSynchronizeFn>(library_,
                                                 "hipDeviceSynchronize");
    stream_create_ =
        ResolveHipSymbol<HipStreamCreateFn>(library_, "hipStreamCreate");
    stream_destroy_ =
        ResolveHipSymbol<HipStreamDestroyFn>(library_, "hipStreamDestroy");
    ASSERT_NE(init_, nullptr);
    ASSERT_NE(launch_, nullptr);
    ASSERT_EQ(init_(0), hipSuccess);

    int device = 0;
    ASSERT_EQ(get_device_(&device), hipSuccess);
    hipDeviceProp_t properties = {};
    ASSERT_EQ(get_properties_(&properties, device), hipSuccess);
    hrx_cts::AmdgpuHipUnalignedWideAccessTestImage image =
        hrx_cts::FindAmdgpuHipUnalignedWideAccessTestImage(
            properties.gcnArchName);
    ASSERT_NE(image.file, nullptr)
        << "no embedded HSACO for " << properties.gcnArchName;
    ASSERT_EQ(module_load_data_(&module_, image.file->data), hipSuccess);
  }

  void TearDown() override {
    if (module_ && module_unload_) {
      (void)module_unload_(module_);
    }
    if (library_) {
      dlclose(library_);
    }
  }

  // Every lane copies |width| bytes through one wide load/store at
  // lane * 32 + |offset|, and the whole destination is checked: a
  // truncated store shows up as bytes landing outside the lane's span and
  // a truncated load as wrong bytes inside it. |stream| selects the queue
  // the dispatch runs on: provisioned and grown queues can differ.
  void RunCell(const char* function_name, unsigned int width,
               unsigned int offset, bool host_backed, hipStream_t stream) {
    hipFunction_t function = nullptr;
    ASSERT_EQ(module_get_function_(&function, module_, function_name),
              hipSuccess);

    void* source = nullptr;
    void* destination = nullptr;
    if (host_backed) {
      ASSERT_EQ(host_malloc_(&source, kBufferSize, 0), hipSuccess);
      ASSERT_EQ(host_malloc_(&destination, kBufferSize, 0), hipSuccess);
    } else {
      ASSERT_EQ(malloc_(reinterpret_cast<hipDeviceptr_t*>(&source),
                        kBufferSize),
                hipSuccess);
      ASSERT_EQ(malloc_(reinterpret_cast<hipDeviceptr_t*>(&destination),
                        kBufferSize),
                hipSuccess);
    }

    std::vector<unsigned char> pattern(kBufferSize);
    for (size_t i = 0; i < pattern.size(); ++i) {
      pattern[i] = static_cast<unsigned char>(i * 31u + 7u);
    }
    std::vector<unsigned char> zeros(kBufferSize, 0);
    ASSERT_EQ(memcpy_(source, pattern.data(), kBufferSize,
                      hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(memcpy_(destination, zeros.data(), kBufferSize,
                      hipMemcpyHostToDevice),
              hipSuccess);

    void* arguments[] = {&destination, &source, const_cast<unsigned*>(&offset)};
    ASSERT_EQ(launch_(function, 1, 1, 1, kLaneCount, 1, 1, 0, stream,
                      arguments, nullptr),
              hipSuccess);
    ASSERT_EQ(synchronize_(), hipSuccess);

    std::vector<unsigned char> expected(kBufferSize, 0);
    for (unsigned int lane = 0; lane < kLaneCount; ++lane) {
      size_t address = lane * kLaneStride + offset;
      for (unsigned int j = 0; j < width; ++j) {
        expected[address + j] = pattern[address + j];
      }
    }
    std::vector<unsigned char> result(kBufferSize, 0);
    ASSERT_EQ(memcpy_(result.data(), destination, kBufferSize,
                      hipMemcpyDeviceToHost),
              hipSuccess);
    for (size_t i = 0; i < result.size(); ++i) {
      EXPECT_EQ(result[i], expected[i])
          << "width=" << width << " offset=" << offset << " byte=" << i
          << (host_backed ? " host-backed" : " device");
    }

    if (host_backed) {
      (void)host_free_(source);
      (void)host_free_(destination);
    } else {
      (void)free_(reinterpret_cast<hipDeviceptr_t>(source));
      (void)free_(reinterpret_cast<hipDeviceptr_t>(destination));
    }
  }

  void RunSweep(bool host_backed, hipStream_t stream) {
    struct {
      const char* name;
      unsigned int width;
    } kernels[] = {
        {"hrx_wide_copy_w1", 1},   {"hrx_wide_copy_w2", 2},
        {"hrx_wide_copy_w4", 4},   {"hrx_wide_copy_w8", 8},
        {"hrx_wide_copy_w16", 16},
    };
    for (const auto& kernel : kernels) {
      // offset 0 is the aligned control; 1..3 are the cells DEFAULT
      // alignment truncates for width >= 2 (and width 2 at odd offsets).
      for (unsigned int offset = 0; offset < 4; ++offset) {
        RunCell(kernel.name, kernel.width, offset, host_backed, stream);
      }
    }
  }

  void* library_ = nullptr;
  hipModule_t module_ = nullptr;
  HipInitFn init_ = nullptr;
  HipGetDeviceFn get_device_ = nullptr;
  HipGetDevicePropertiesR0600Fn get_properties_ = nullptr;
  HipModuleLoadDataFn module_load_data_ = nullptr;
  HipModuleUnloadFn module_unload_ = nullptr;
  HipModuleGetFunctionFn module_get_function_ = nullptr;
  HipModuleLaunchKernelFn launch_ = nullptr;
  HipMallocFn malloc_ = nullptr;
  HipFreeFn free_ = nullptr;
  HipHostMallocFn host_malloc_ = nullptr;
  HipHostFreeFn host_free_ = nullptr;
  HipMemcpyFn memcpy_ = nullptr;
  HipDeviceSynchronizeFn synchronize_ = nullptr;
  HipStreamCreateFn stream_create_ = nullptr;
  HipStreamDestroyFn stream_destroy_ = nullptr;
};

TEST_F(HipUnalignedWideAccessTest, DefaultStreamDeviceMemory) {
  RunSweep(/*host_backed=*/false, /*stream=*/nullptr);
}

TEST_F(HipUnalignedWideAccessTest, DefaultStreamHostPinnedMemory) {
  RunSweep(/*host_backed=*/true, /*stream=*/nullptr);
}

// Created streams take the grown queue path: production workloads run their
// kernels there, and a queue grown without the memory policy carries the
// DEFAULT alignment mode.
TEST_F(HipUnalignedWideAccessTest, CreatedStreamDeviceMemory) {
  hipStream_t stream = nullptr;
  ASSERT_EQ(stream_create_(&stream), hipSuccess);
  RunSweep(/*host_backed=*/false, stream);
  ASSERT_EQ(stream_destroy_(stream), hipSuccess);
}

TEST_F(HipUnalignedWideAccessTest, CreatedStreamHostPinnedMemory) {
  hipStream_t stream = nullptr;
  ASSERT_EQ(stream_create_(&stream), hipSuccess);
  RunSweep(/*host_backed=*/true, stream);
  ASSERT_EQ(stream_destroy_(stream), hipSuccess);
}

}  // namespace
