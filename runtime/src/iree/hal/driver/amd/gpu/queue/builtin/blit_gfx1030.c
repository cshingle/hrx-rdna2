// gfx1030 blit kernel source, embedded as blit_gfx1030.inl next to this file.
// Compile per the header of the .inl; the C is arch-neutral, the arch comes from -mcpu.
// RDNA2 replacement for builtin/blit.loom, compiled for gfx1030.
//
// ABI (iree_hal_amd_gpu_blit_arguments_t, 80-byte kernarg segment):
//   u64 source@0, u64 target@8, u64 length@16, u32 pattern@24, u32 fill@28,
//   u64 source_row_stride@32, u64 source_slice_stride@40,
//   u64 target_row_stride@48, u64 target_slice_stride@56,
//   u32 row_count@64, u32 slice_count@68, u32 groups_y@72, u32 groups_z@76.
// Each 64-lane group covers 1024 bytes per X-loop iteration, lane l copies
// bytes [l*16, l*16+16) of the current row. Exact-width tails never touch
// padding. Misaligned rows fall back to byte copies; staging reserves are
// only 8-byte aligned, so this path is live, not decorative.
#include <stddef.h>
#include <stdint.h>

#define __kernel __attribute__((amdgpu_kernel))
#define __reqd_wg __attribute__((reqd_work_group_size(64, 1, 1)))

static inline void copy16(const uint8_t* sp, uint8_t* tp) {
  uint64_t lo, hi;
  __builtin_memcpy(&lo, sp, 8);
  __builtin_memcpy(&hi, sp + 8, 8);
  __builtin_memcpy(tp, &lo, 8);
  __builtin_memcpy(tp + 8, &hi, 8);
}

static inline void fill16(uint8_t* tp, uint32_t pattern) {
  uint8_t bytes[4];
  __builtin_memcpy(bytes, &pattern, 4);
  if ((((uint64_t)(size_t)tp) & 15) == 0) {
    uint64_t v = (uint64_t)pattern | ((uint64_t)pattern << 32);
    __builtin_memcpy(tp, &v, 8);
    __builtin_memcpy(tp + 8, &v, 8);
  } else {
    for (int i = 0; i < 16; ++i) tp[i] = bytes[i & 3];
  }
}

extern "C" __kernel __reqd_wg void blit(
    const void* source, void* target, uint64_t length, uint32_t pattern,
    uint32_t fill, uint64_t source_row_stride, uint64_t source_slice_stride,
    uint64_t target_row_stride, uint64_t target_slice_stride,
    uint32_t row_count, uint32_t slice_count, uint32_t groups_y,
    uint32_t groups_z) {
  const uint32_t group = __builtin_amdgcn_workgroup_id_x();
  const uint32_t lane = __builtin_amdgcn_workitem_id_x();
  const uint64_t begin = ((uint64_t)group * 64u + lane) * 16ull;
  const uint64_t stride = 262144ull;  // 256 groups x 1024 bytes.
  const int copy = fill == 0;
  for (uint32_t z = __builtin_amdgcn_workgroup_id_z(); z < slice_count;
       z += groups_z) {
    const uint64_t zso = (uint64_t)z * source_slice_stride;
    const uint64_t zto = (uint64_t)z * target_slice_stride;
    for (uint32_t y = __builtin_amdgcn_workgroup_id_y(); y < row_count;
         y += groups_y) {
      const uint8_t* sp0 = (const uint8_t*)source + zso +
                           (uint64_t)y * source_row_stride;
      uint8_t* tp0 = (uint8_t*)target + zto + (uint64_t)y * target_row_stride;
      for (uint64_t off = begin; off < length; off += stride) {
        const uint64_t rem = length - off;
        const uint8_t* sp = sp0 + off;
        uint8_t* tp = tp0 + off;
        if (rem >= 16) {
          if (copy) {
            copy16(sp, tp);
          } else {
            fill16(tp, pattern);
          }
          continue;
        }
        const uint32_t tail = (uint32_t)rem;
        if (tail & 8) {
          if (copy) {
            for (int i = 0; i < 8; ++i) tp[i] = sp[i];
          } else {
            for (int i = 0; i < 8; ++i) tp[i] = ((const uint8_t*)&pattern)[i & 3];
          }
        }
        if (tail & 4) {
          const uint64_t at = tail & 8;
          if (copy) {
            for (int i = 0; i < 4; ++i) tp[at + i] = sp[at + i];
          } else {
            for (int i = 0; i < 4; ++i) tp[at + i] = ((const uint8_t*)&pattern)[i];
          }
        }
        if (tail & 2) {
          const uint64_t at = tail & 12;
          if (copy) {
            tp[at] = sp[at];
            tp[at + 1] = sp[at + 1];
          } else {
            tp[at] = (uint8_t)pattern;
            tp[at + 1] = (uint8_t)(pattern >> 8);
          }
        }
        if (tail & 1) {
          const uint64_t at = tail & 14;
          if (copy) {
            tp[at] = sp[at];
          } else {
            tp[at] = (uint8_t)(pattern >> ((tail & 2) ? 8 : 0));
          }
        }
      }
    }
  }
}
