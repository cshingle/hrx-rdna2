// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef HRX_CTS_CORE_AMDGPU_HIP_UNALIGNED_WIDE_ACCESS_TEST_DATA_HPP_
#define HRX_CTS_CORE_AMDGPU_HIP_UNALIGNED_WIDE_ACCESS_TEST_DATA_HPP_

#include "libhrx/cts/core/amdgpu_test_data.hpp"
#include "libhrx/cts/tests/hip/amdgpu_hip_unaligned_wide_access_test_kernels.h"

namespace hrx_cts {

using AmdgpuHipUnalignedWideAccessTestImage = AmdgpuTestImage<iree_file_toc_t>;

inline AmdgpuHipUnalignedWideAccessTestImage
FindAmdgpuHipUnalignedWideAccessTestImage(std::string architecture) {
  const iree_file_toc_t* toc =
      hrx_cts_amdgpu_hip_unaligned_wide_access_test_kernels_create();
  return FindAmdgpuTestImage(
      std::move(architecture), "hrx_cts_hip_unaligned_wide_access_kernel_",
      toc, hrx_cts_amdgpu_hip_unaligned_wide_access_test_kernels_size());
}

}  // namespace hrx_cts

#endif  // HRX_CTS_CORE_AMDGPU_HIP_UNALIGNED_WIDE_ACCESS_TEST_DATA_HPP_
