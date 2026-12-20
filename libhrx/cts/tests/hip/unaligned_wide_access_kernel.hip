// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

// Wide accesses at byte addresses not aligned to the access width.
// Each lane copies W bytes from in + address to out + address with a single
// load/store of width W, at address lane * 32 + offset. The lane-dependent
// address keeps the accesses on the vector path; a queue left at alignment
// mode DEFAULT truncates a wide access address to addr & ~(min(W, 4) - 1):
// the load then reads wrong bytes and the store lands elsewhere, visible as
// misplaced bytes in |out|. Only the queue's UNALIGNED alignment mode (set
// through the memory policy at VM acquire) keeps every width x offset cell
// exact. W=1 is the control: it stays exact under either alignment mode.
// The 32-byte lane stride keeps the widest access (16 bytes at offset 3)
// inside one lane's span, so cells never overlap.

typedef unsigned long long u64x2 __attribute__((ext_vector_type(2)));

extern "C" __attribute__((global)) void hrx_wide_copy_w1(
    unsigned char* out, const unsigned char* in, unsigned int offset) {
  unsigned int address = __builtin_amdgcn_workitem_id_x() * 32u + offset;
  out[address] = in[address];
}

extern "C" __attribute__((global)) void hrx_wide_copy_w2(
    unsigned char* out, const unsigned char* in, unsigned int offset) {
  unsigned int address = __builtin_amdgcn_workitem_id_x() * 32u + offset;
  *reinterpret_cast<unsigned short*>(out + address) =
      *reinterpret_cast<const unsigned short*>(in + address);
}

extern "C" __attribute__((global)) void hrx_wide_copy_w4(
    unsigned char* out, const unsigned char* in, unsigned int offset) {
  unsigned int address = __builtin_amdgcn_workitem_id_x() * 32u + offset;
  *reinterpret_cast<unsigned*>(out + address) =
      *reinterpret_cast<const unsigned*>(in + address);
}

extern "C" __attribute__((global)) void hrx_wide_copy_w8(
    unsigned char* out, const unsigned char* in, unsigned int offset) {
  unsigned int address = __builtin_amdgcn_workitem_id_x() * 32u + offset;
  *reinterpret_cast<unsigned long long*>(out + address) =
      *reinterpret_cast<const unsigned long long*>(in + address);
}

extern "C" __attribute__((global)) void hrx_wide_copy_w16(
    unsigned char* out, const unsigned char* in, unsigned int offset) {
  unsigned int address = __builtin_amdgcn_workitem_id_x() * 32u + offset;
  *reinterpret_cast<u64x2*>(out + address) =
      *reinterpret_cast<const u64x2*>(in + address);
}
