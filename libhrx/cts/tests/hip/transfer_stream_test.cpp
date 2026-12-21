// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

// hipHRXStreamCreateTransfer conformance: argument validation, the documented
// no-transfer-family fallback, copies completing on the transfer queue, and
// dispatch being rejected on a stream that has no dispatch role.

#include <cstdint>
#include <vector>

#include "binding/hip/api.h"
#include "binding/hip/hip_dso_test_util.h"
#include "iree/testing/gtest.h"
#include "libhrx/cts/core/amdgpu_executable_test_data.hpp"

namespace {

class HipTransferStreamTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_TRUE(library_.Open()) << library_.error();
    ASSERT_EQ(hipSuccess, Resolve<decltype(&hipInit)>("hipInit")(0));
  }

  static void TearDownTestSuite() {
    if (!library_.is_open()) {
      return;
    }
    EXPECT_EQ(hipSuccess, Resolve<decltype(&hipHALDeinit)>("hipHALDeinit")());
    EXPECT_TRUE(library_.Close()) << library_.error();
  }

  void SetUp() override {
    create_transfer_ = Resolve<decltype(&hipHRXStreamCreateTransfer)>(
        "hipHRXStreamCreateTransfer");
    ASSERT_NE(nullptr, create_transfer_);
  }

  void TearDown() override {
    if (stream_) {
      EXPECT_EQ(hipSuccess,
                Resolve<decltype(&hipStreamDestroy)>("hipStreamDestroy")(
                    stream_));
      stream_ = nullptr;
    }
    if (module_) {
      EXPECT_EQ(hipSuccess, Resolve<decltype(&hipModuleUnload)>(
                                "hipModuleUnload")(module_));
      module_ = nullptr;
    }
    if (device_buffer_) {
      EXPECT_EQ(hipSuccess,
                Resolve<decltype(&hipFree)>("hipFree")(device_buffer_));
      device_buffer_ = nullptr;
    }
  }

  // Creates the transfer stream or skips the test: hipErrorNotSupported is
  // the documented contract on a device that exposes no transfer family.
  void RequireTransferStream() {
    const hipError_t result =
        create_transfer_(&stream_, hipStreamNonBlocking);
    if (result == hipErrorNotSupported) {
      GTEST_SKIP() << "device has no transfer queue family";
    }
    ASSERT_EQ(hipSuccess, result);
    ASSERT_NE(nullptr, stream_);
  }

  template <typename T>
  static T Resolve(const char* name) {
    T function = library_.Resolve<T>(name);
    EXPECT_NE(nullptr, function) << name << ": " << library_.error();
    return function;
  }

  static inline hrx::hip::testing::HipDso library_;
  decltype(&hipHRXStreamCreateTransfer) create_transfer_ = nullptr;
  hipStream_t stream_ = nullptr;
  hipModule_t module_ = nullptr;
  hipDeviceptr_t device_buffer_ = nullptr;
};

TEST_F(HipTransferStreamTest, RejectsInvalidArguments) {
  EXPECT_EQ(hipErrorInvalidValue,
            create_transfer_(nullptr, hipStreamNonBlocking));
  hipStream_t stream = nullptr;
  EXPECT_EQ(hipErrorInvalidValue, create_transfer_(&stream, 0x7fffu));
  EXPECT_EQ(nullptr, stream);
  // Consume the residue left by the rejected calls.
  Resolve<decltype(&hipGetLastError)>("hipGetLastError")();
}

TEST_F(HipTransferStreamTest, CopiesCompleteOnTheTransferStream) {
  RequireTransferStream();

  constexpr uint32_t kCount = 4096;
  std::vector<uint32_t> source(kCount);
  for (uint32_t i = 0; i < kCount; ++i) {
    source[i] = 0xA5000000u + i;
  }
  ASSERT_EQ(hipSuccess, Resolve<decltype(&hipMalloc)>("hipMalloc")(
                            &device_buffer_, sizeof(uint32_t) * kCount));

  const auto copy_async =
      Resolve<decltype(&hipMemcpyAsync)>("hipMemcpyAsync");
  const auto synchronize =
      Resolve<decltype(&hipStreamSynchronize)>("hipStreamSynchronize");
  ASSERT_EQ(hipSuccess, copy_async(device_buffer_, source.data(),
                                   sizeof(uint32_t) * kCount,
                                   hipMemcpyHostToDevice, stream_));
  ASSERT_EQ(hipSuccess, synchronize(stream_));

  std::vector<uint32_t> readback(kCount, 0);
  ASSERT_EQ(hipSuccess, copy_async(readback.data(), device_buffer_,
                                   sizeof(uint32_t) * kCount,
                                   hipMemcpyDeviceToHost, stream_));
  ASSERT_EQ(hipSuccess, synchronize(stream_));
  EXPECT_EQ(source, readback);
}

TEST_F(HipTransferStreamTest, DispatchIsRejectedOnTheTransferStream) {
  RequireTransferStream();

  hipDeviceProp_t properties = {};
  ASSERT_EQ(hipSuccess, Resolve<decltype(&hipGetDevicePropertiesR0600)>(
                            "hipGetDevicePropertiesR0600")(&properties,
                                                           /*device=*/0));
  const auto image =
      hrx_cts::FindAmdgpuExecutableTestImage(properties.gcnArchName);
  ASSERT_NE(nullptr, image.file);
  ASSERT_EQ(hipSuccess, Resolve<decltype(&hipModuleLoadData)>(
                            "hipModuleLoadData")(&module_, image.file->data));
  hipFunction_t store_function = nullptr;
  ASSERT_EQ(hipSuccess,
            Resolve<decltype(&hipModuleGetFunction)>("hipModuleGetFunction")(
                &store_function, module_, "hrx_store_output"));

  ASSERT_EQ(hipSuccess, Resolve<decltype(&hipMalloc)>("hipMalloc")(
                            &device_buffer_, sizeof(uint32_t)));
  uint32_t value = 31u;
  void* arguments[] = {&device_buffer_, &value};
  const hipError_t launch_result =
      Resolve<decltype(&hipModuleLaunchKernel)>("hipModuleLaunchKernel")(
          store_function, 1, 1, 1, 1, 1, 1, /*shared_memory_bytes=*/0, stream_,
          arguments, /*extra=*/nullptr);
  EXPECT_NE(hipSuccess, launch_result)
      << "dispatch on a transfer-only queue must be rejected";
  // Consume the residue so the next test's first call sees a clean slate.
  Resolve<decltype(&hipGetLastError)>("hipGetLastError")();
}

}  // namespace
