// SPDX-License-Identifier: Apache-2.0
// gfx906 W4A8 dot4 primitives.
//
// WHY INLINE ASM. The clang builtin __builtin_amdgcn_sdot4 compiles for
// -mcpu=gfx906 to NO dot instruction at all - it is expanded into ~30 scalar
// operations (v_cndmask_b32_e32, v_mul_f16_e32, v_madmk_f16, ...). The same
// source for -mcpu=gfx908 emits v_dot8c_i32_i4_e32, i.e. the AMDGPU backend
// selects dot instructions for gfx908+ only. The ASSEMBLER, however, accepts
// v_dot4_i32_i8 for gfx906 (llvm-mc -mcpu=gfx906 -> exit 0, object
// disassembles to v_dot4_i32_i8), and the instruction executes correctly on an
// MI50. So the dot has to be reached through inline asm.
//
// SEMANTICS (measured lane by lane on an MI50): the result is
//     sum_{i=0..3} a[i] * b[i]
// over the four int8 lanes, little-endian within each 32-bit word, SIGNED, with
// no lane reversal and no signed/unsigned asymmetry. Plain dp4a.
//
// OPERAND ORDER is VOP3-style: dst, src1, src2, src0. The 4th operand (src0)
// is an addend and 0 is fine; a separate clamp modifier exists for saturation.
//
// ILP. The gfx906 dot study measured ~22 TOPS for a dependency-chained dot4 and
// ~43-44 TOPS with four independent accumulators. The helpers below therefore
// issue FOUR dot4 per weight word into FOUR separate accumulators; callers must
// keep them independent.

#pragma once

#include <cstdint>

// One dot4: r += sum_i a[i]*b[i] over the four int8 lanes of a and b.
// The 4th operand (src0) is an addend.
__device__ __forceinline__ int32_t gfx906_dot4_i8(
    int32_t a, int32_t b, int32_t acc) {
  int32_t r;
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
               : "=v"(r)
               : "v"(a), "v"(b), "v"(0));
  return r + acc;
}

// Four INDEPENDENT dot4 accumulators over one 32-bit weight word.
// `wa`/`wb` hold four int8 lanes each; `acc[0..3]` are the accumulators.
// Returns nothing; the caller sums acc[] with the weight/activation scales.
//
// The weight word here is already the int8 operand (i.e. (q - zero) packed
// into four int8 lanes); the activation word is the int8 activation.
__device__ __forceinline__ void gfx906_dot4_i8_ilp4(
    int32_t wa, int32_t wb, int32_t& acc0, int32_t& acc1,
    int32_t& acc2, int32_t& acc3) {
  int32_t r0, r1, r2, r3;
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
               : "=v"(r0)
               : "v"(wa), "v"(wb), "v"(0));
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
               : "=v"(r1)
               : "v"(wa), "v"(wb), "v"(0));
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
               : "=v"(r2)
               : "v"(wa), "v"(wb), "v"(0));
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
               : "=v"(r3)
               : "v"(wa), "v"(wb), "v"(0));
  acc0 += r0;
  acc1 += r1;
  acc2 += r2;
  acc3 += r3;
}
