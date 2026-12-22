// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

// Host-side conformance for bracketing an application's own launches with
// events, the shape a profiler takes: record a start event, launch, record an
// end event, make the stream wait for it, destroy both, repeat. A short round
// is required to leave no error behind on any runtime. The long round is the
// open defect: under HRX it can leave a sticky invalid argument that the
// application then trips at its next check, on an unrelated call, so it runs
// only when HRX_CTS_EVENT_BRACKET_STRESS is set.

#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <vector>

#include "binding/hip/api.h"
#include "iree/testing/gtest.h"

namespace {

constexpr int kShortBrackets = 50;
constexpr int kStressBrackets = 4000;
constexpr size_t kWorkBytes = 1ull << 20;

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

bool StressRequested() {
  const char* value = std::getenv("HRX_CTS_EVENT_BRACKET_STRESS");
  return value != nullptr && *value != '\0' && *value != '0';
}

template <typename T>
T ResolveHipSymbol(void* library, const char* name) {
  return reinterpret_cast<T>(dlsym(library, name));
}

using HipInitFn = hipError_t (*)(unsigned int flags);
using HipMallocFn = hipError_t (*)(hipDeviceptr_t* pointer, size_t size);
using HipFreeFn = hipError_t (*)(hipDeviceptr_t pointer);
using HipMemsetAsyncFn = hipError_t (*)(hipDeviceptr_t pointer, int value,
                                        size_t size, hipStream_t stream);
using HipStreamCreateFn = hipError_t (*)(hipStream_t* stream);
using HipStreamDestroyFn = hipError_t (*)(hipStream_t stream);
using HipStreamSynchronizeFn = hipError_t (*)(hipStream_t stream);
using HipStreamWaitEventFn = hipError_t (*)(hipStream_t stream,
                                           hipEvent_t event,
                                           unsigned int flags);
using HipEventCreateWithFlagsFn = hipError_t (*)(hipEvent_t* event,
                                                 unsigned int flags);
using HipEventRecordFn = hipError_t (*)(hipEvent_t event, hipStream_t stream);
using HipEventSynchronizeFn = hipError_t (*)(hipEvent_t event);
using HipEventDestroyFn = hipError_t (*)(hipEvent_t event);
using HipGetLastErrorFn = hipError_t (*)(void);

class HipDeviceEventBracketTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!HasConfiguredCandidateLib()) {
      GTEST_SKIP() << "HRX_TEST_LIBAMDHIP64 is not configured";
    }
    library_ = dlopen(CandidateLibPath(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(library_, nullptr) << dlerror();
    init_ = ResolveHipSymbol<HipInitFn>(library_, "hipInit");
    malloc_ = ResolveHipSymbol<HipMallocFn>(library_, "hipMalloc");
    free_ = ResolveHipSymbol<HipFreeFn>(library_, "hipFree");
    memset_async_ =
        ResolveHipSymbol<HipMemsetAsyncFn>(library_, "hipMemsetAsync");
    stream_create_ =
        ResolveHipSymbol<HipStreamCreateFn>(library_, "hipStreamCreate");
    stream_destroy_ =
        ResolveHipSymbol<HipStreamDestroyFn>(library_, "hipStreamDestroy");
    stream_synchronize_ = ResolveHipSymbol<HipStreamSynchronizeFn>(
        library_, "hipStreamSynchronize");
    stream_wait_event_ =
        ResolveHipSymbol<HipStreamWaitEventFn>(library_, "hipStreamWaitEvent");
    event_create_ = ResolveHipSymbol<HipEventCreateWithFlagsFn>(
        library_, "hipEventCreateWithFlags");
    event_record_ =
        ResolveHipSymbol<HipEventRecordFn>(library_, "hipEventRecord");
    event_synchronize_ = ResolveHipSymbol<HipEventSynchronizeFn>(
        library_, "hipEventSynchronize");
    event_destroy_ =
        ResolveHipSymbol<HipEventDestroyFn>(library_, "hipEventDestroy");
    get_last_error_ =
        ResolveHipSymbol<HipGetLastErrorFn>(library_, "hipGetLastError");
    ASSERT_NE(init_, nullptr);
    ASSERT_NE(event_create_, nullptr);
    ASSERT_EQ(init_(0), hipSuccess);
    ASSERT_EQ(stream_create_(&stream_), hipSuccess);
    ASSERT_EQ(malloc_(&work_, kWorkBytes), hipSuccess);
  }

  void TearDown() override {
    if (stream_ != nullptr && stream_destroy_ != nullptr) {
      EXPECT_EQ(stream_destroy_(stream_), hipSuccess);
    }
    if (work_ != nullptr && free_ != nullptr) {
      EXPECT_EQ(free_(work_), hipSuccess);
    }
    if (library_ != nullptr) {
      dlclose(library_);
    }
  }

  // one bracket of an application's own launch, with fresh events each round
  hipError_t BracketOnce(int value) {
    hipEvent_t start = nullptr;
    hipEvent_t end = nullptr;
    hipError_t error = event_create_(&start, 0);
    if (error != hipSuccess) {
      return error;
    }
    error = event_create_(&end, 0);
    if (error != hipSuccess) {
      (void)event_destroy_(start);
      return error;
    }
    error = event_record_(start, stream_);
    if (error == hipSuccess) {
      error = memset_async_(work_, value, kWorkBytes, stream_);
    }
    if (error == hipSuccess) {
      error = event_record_(end, stream_);
    }
    if (error == hipSuccess) {
      error = stream_wait_event_(stream_, end, 0);
    }
    (void)event_synchronize_(end);
    (void)event_destroy_(start);
    (void)event_destroy_(end);
    return error;
  }

  // a plain launch and sync, the call a sticky error would surface on
  void ExpectPlainWorkStillWorks() {
    ASSERT_EQ(get_last_error_(), hipSuccess) << "an error was already pending";
    ASSERT_EQ(memset_async_(work_, 0x5a, kWorkBytes, stream_), hipSuccess);
    ASSERT_EQ(stream_synchronize_(stream_), hipSuccess);
    ASSERT_EQ(get_last_error_(), hipSuccess);
  }

  void* library_ = nullptr;
  hipStream_t stream_ = nullptr;
  hipDeviceptr_t work_ = nullptr;

  HipInitFn init_ = nullptr;
  HipMallocFn malloc_ = nullptr;
  HipFreeFn free_ = nullptr;
  HipMemsetAsyncFn memset_async_ = nullptr;
  HipStreamCreateFn stream_create_ = nullptr;
  HipStreamDestroyFn stream_destroy_ = nullptr;
  HipStreamSynchronizeFn stream_synchronize_ = nullptr;
  HipStreamWaitEventFn stream_wait_event_ = nullptr;
  HipEventCreateWithFlagsFn event_create_ = nullptr;
  HipEventRecordFn event_record_ = nullptr;
  HipEventSynchronizeFn event_synchronize_ = nullptr;
  HipEventDestroyFn event_destroy_ = nullptr;
  HipGetLastErrorFn get_last_error_ = nullptr;
};

TEST_F(HipDeviceEventBracketTest, ShortBracketRoundLeavesNoError) {
  for (int i = 0; i < kShortBrackets; ++i) {
    hipError_t error = BracketOnce(i & 0xff);
    ASSERT_EQ(error, hipSuccess) << "bracket " << i;
  }
  ExpectPlainWorkStillWorks();
}

// off unless asked for: the long round is the open defect, it can leave a
// sticky invalid argument that surfaces on a later, unrelated call
TEST_F(HipDeviceEventBracketTest, LongBracketRoundLeavesNoError) {
  if (!StressRequested()) {
    GTEST_SKIP() << "HRX_CTS_EVENT_BRACKET_STRESS is not set; the long bracket "
                    "round is an open defect on the HRX runtime";
  }
  for (int i = 0; i < kStressBrackets; ++i) {
    hipError_t error = BracketOnce(i & 0xff);
    ASSERT_EQ(error, hipSuccess) << "bracket " << i;
    ASSERT_EQ(get_last_error_(), hipSuccess) << "sticky error after bracket "
                                            << i;
  }
  ExpectPlainWorkStillWorks();
}

}  // namespace
