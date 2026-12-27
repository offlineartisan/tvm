// SPDX-License-Identifier: Apache-2.0
// C ABI header for `libtvm_rattle.so` (paired proved `base` and `opt` x86-64 Linux Rattle kernels).
#ifndef TVM_RATTLE_H_
#define TVM_RATTLE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Exact Rattle model of `builtin_fp16.h::__extendXfYf2__<uint16_t, uint16_t, 10, float, uint32_t, 23>`.
uint32_t tvm_rattle_fp16_to_f32_bits_base(uint16_t bits);

// Returns 6-bit comparison mask: bit0=(==), bit1=(!=), bit2=(<), bit3=(>), bit4=(<=), bit5=(>=).
uint8_t tvm_rattle_fp16_cmp_mask_base(uint16_t a, uint16_t b);
uint8_t tvm_rattle_fp16_cmp_mask_opt(uint16_t a, uint16_t b);

// Batch IEEE-754 binary16 `<`: out[i] = (a[i] < b[i]) ? 1 : 0.
// Preconditions: a_ptr, b_ptr, out_ptr non-NULL and non-aliasing; a_len == b_len == out_len.
// Returns 0 on success, -1 on length mismatch.
int32_t tvm_rattle_fp16_cmp_lt_batch_base(const uint16_t* a_ptr, size_t a_len,
                                          const uint16_t* b_ptr, size_t b_len, uint8_t* out_ptr,
                                          size_t out_len);
int32_t tvm_rattle_fp16_cmp_lt_batch_opt(const uint16_t* a_ptr, size_t a_len,
                                         const uint16_t* b_ptr, size_t b_len, uint8_t* out_ptr,
                                         size_t out_len);

// Batch signed 16-bit ordered-key decode + NaN scan.
// Preconditions: src_ptr, keys_ptr non-NULL and non-aliasing; src_len == keys_len.
// Returns 1 if any element in src is NaN, 0 if all elements are non-NaN, -1 on length mismatch.
int32_t tvm_rattle_fp16_ordered_keys_base(const uint16_t* src_ptr, size_t src_len,
                                          int16_t* keys_ptr, size_t keys_len);
int32_t tvm_rattle_fp16_ordered_keys_opt(const uint16_t* src_ptr, size_t src_len,
                                         int16_t* keys_ptr, size_t keys_len);

// Batch unsigned 16-bit stable radix-key decode + NaN scan.
// Preconditions: src_ptr, keys_ptr non-NULL and non-aliasing; src_len == keys_len.
// is_ascend: nonzero = ascending, 0 = descending.
// Returns 1 if any element in src is NaN, 0 if all elements are non-NaN, -1 on length mismatch.
int32_t tvm_rattle_fp16_radix_keys_base(const uint16_t* src_ptr, size_t src_len,
                                        uint16_t* keys_ptr, size_t keys_len, uint8_t is_ascend);
int32_t tvm_rattle_fp16_radix_keys_opt(const uint16_t* src_ptr, size_t src_len,
                                       uint16_t* keys_ptr, size_t keys_len, uint8_t is_ascend);

#ifdef __cplusplus
}
#endif

#endif  // TVM_RATTLE_H_
