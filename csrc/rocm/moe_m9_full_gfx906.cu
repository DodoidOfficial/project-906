// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Milestone 6 (in-tree): the GLM-5.3-Flash TP4 decode MoE
// chain for gfx906 (MI50, wave64) collapsed into THREE HIP kernels.
//
//   1. router_gemm_topk_gfx906(x, w_gate, e_bias, topk, scale, renorm)
//        Fuses the router GEMM ([M,4096] @ [4096,288]) + sigmoid +
//        e_score_correction_bias + top-8 + unbiased weight gather +
//        renorm*scale into ONE launch.  Replaces `rocm_unquantized_gemm_impl`
//        (a skinny fp16 GEMM) + `grouped_topk` (~6 eager ops).
//
//   2. moe_gemm1_m9_gfx906(x, w1, w1_s, w1_zp, topk_ids)
//        A DIRECT-INDEXED W4A16 gemm1: it reads the router's `topk_ids`
//        [M, topk] and computes, for every (token, slot) pair, the row
//             x[token] @ dequant(w1[expert])
//        in ROUTING ORDER, so the output rows are exactly the rows
//        `moe_fused2` wants.  No `moe_align_block_size`, no expert sort, no
//        `w1_out.zero_()` memset.
//
//   3. moe_fused2_m9_res_gfx906(a, w2, s2, z2, topk_w, topk_ids, residual)
//        The M2 fused "clamped-swiglu + gemm2 + router-weighted top-k
//        reduce" kernel, extended with an optional `residual` epilogue (the
//        shared-expert output `se_out`), so the separate `moe_out + se_out`
//        launch + HBM round-trip disappear.
//
// WHY THE SHAPES ARE WHAT THEY ARE
//
//   * gfx906 has NO MFMA: the dot product is `v_dot2_f32_f16`
//     (`__ockl_fdot2`), so the design is bandwidth- and instruction-bound.
//
//   * The router GEMM (K=4096, E=288) reads 2.4 MB of weights.  It is
//     split over (expert chunk) x (K chunk): every CTA owns a small set of
//     experts and a slice of K, so each weight byte is read exactly once
//     and the machine is filled even at M=1.  The per-CTA partial logits
//     are combined by the LAST CTA of each token (a fence + an atomic
//     counter), which also runs the top-k -- still a single launch.
//
//   * gemm1 is a W4A16 GEMM (K=4096, N=1024 per expert).  It is bandwidth
//     bound: only the `M*topk` selected experts are read.  One CTA per
//     (slot, column block, K chunk); the waves of a CTA split K and reduce
//     through LDS, and a K-split across CTAs (a deterministic last-CTA
//     reduction) fills the machine at small M.
//
//   * gemm2 (M2) is unchanged in structure: one CTA per (token,
//     64*NPT column block), NWAVES waves per CTA, one expert slot per
//     wave, the activation staged in LDS, the router weight folded into
//     the fp32 accumulator, the top-k reduce as a cross-wave LDS sum, and
//     a DIRECT STORE (no `output.zero_()`).
//
// Built as part of vLLM's _rocm_C extension (see CMakeLists.txt).

#include <torch/all.h>
#include <c10/hip/HIPGuard.h>
#include <ATen/hip/HIPContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdlib>
#include <map>

namespace m6_moe {

// ---------------------------------------------------------------------------
// device helpers (shared with the M2 prototype)
// ---------------------------------------------------------------------------

// sigmoid in fp32: 1 / (1 + exp(-x)), matching torch's fp32 sigmoid closely.
__forceinline__ __device__ float sigmoidf32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// The swiglu activation used by the fused2 kernel: exactly the math of
// csrc/activation_kernels.cu silu_and_mul_clamp (fp32 in, one rounding to
// fp16): out = silu(clamp(gate)) * clamp(up). alpha scales the sigmoid
// input; beta is gated out on the Python side (the kernel carries none).
__forceinline__ __device__ half swiglu_clamp(half g_in, half u_in, float limit,
                                             float alpha) {
  float g = __half2float(g_in);
  float u = __half2float(u_in);
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fmaxf(fminf(u, limit), -limit);
  }
  float s = g / (1.0f + expf(-g * alpha));
  return __float2half_rn(s * u);
}

// 8 consecutive halves must be 16B-aligned: one ds_read_b128 instead of
// four ds_read_b32 (halves LDS instruction pressure in the K-loop).
__forceinline__ __device__ float dot22_8_f(half2 (&dq)[4], const half* a_ptr) {
  union {
    uint4 u;
    half2 h[4];
  } v;
  v.u = *(const uint4*)a_ptr;
  float result = {};
  #pragma unroll
  for (int i = 0; i < 4; i++)
    result = __ockl_fdot2(dq[i], v.h[i], result, true);
  return result;
}

// Precompute scale-baked dequant constants for one zero/scale pair.
//   z1z16[0] = scale * (-1024 - zero)   ("low" pairs: q + 1024)
//   z1z16[1] = scale * (-64 - zero)     ("high" pairs: q*16 + 1024)
//   y1z16[0] = scale * 1
//   y1z16[1] = scale * (1/16)
__forceinline__ __device__ void prep_zero_scale_fp16(uint32_t zero, half scale,
                                                     half2 (&z1z16)[2],
                                                     half2 (&y1y16)[2]) {
  half z1 = __float2half_rn(-1024.0f - (float)zero);
  half z16 = __hsub(__int2half_rn(-64), __int2half_rn((int)zero));

  half2 scale2 = __half2half2(scale);
  z1z16[0] = __hmul2(scale2, __half2half2(z1));
  z1z16[1] = __hmul2(scale2, __half2half2(z16));

  half y1 = __float2half_rn(1.0f);
  half y16 = __float2half_rn(1.0f / 16.0f);
  y1y16[0] = __hmul2(scale2, __half2half2(y1));
  y1y16[1] = __hmul2(scale2, __half2half2(y16));
}

// Dequantize one int32 (8 shuffled 4-bit weights) into 4 half2 pairs with the
// scale baked in: dq[j] = (q[2j], q[2j+1]) * scale - zero * scale.
__forceinline__ __device__ void dequant_4bit_8_fp16(uint32_t qa,
                                                    half2 (&dq)[4],
                                                    half2 (&z1z16)[2],
                                                    half2 (&y1y16)[2]) {
  const uint32_t c0 = 0x64006400;

  union {
    uint32_t u;
    half2 h2;
  } q0, q1, q2, q3;
  q0.u = (qa & 0x000F000F) | c0;  // half2(q[0]+1024, q[1]+1024)
  q1.u = (qa & 0x00F000F0) | c0;  // half2(q[2]*16+1024, q[3]*16+1024)
  uint32_t qa_hi = qa >> 8;
  q2.u = (qa_hi & 0x000F000F) | c0;  // half2(q[4]+1024, q[5]+1024)
  q3.u = (qa_hi & 0x00F000F0) | c0;  // half2(q[6]*16+1024, q[7]*16+1024)

  dq[0] = __hfma2(q0.h2, y1y16[0], z1z16[0]);
  dq[1] = __hfma2(q1.h2, y1y16[1], z1z16[1]);
  dq[2] = __hfma2(q2.h2, y1y16[0], z1z16[0]);
  dq[3] = __hfma2(q3.h2, y1y16[1], z1z16[1]);
}

// IEEE754 float -> uint32 with the same ordering (monotonic).
__forceinline__ __device__ uint32_t float_to_ordered_u32(float f) {
  uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__forceinline__ __device__ uint64_t make_key(float score, int id) {
  return ((uint64_t)float_to_ordered_u32(score) << 32) |
         (uint64_t)(0xFFFFFFFFu - (uint32_t)id);
}

__forceinline__ __device__ int key_id(uint64_t k) {
  return (int)(0xFFFFFFFFu - (uint32_t)(k & 0xFFFFFFFFu));
}

// Insert `key` into a descending (best-first) list of TOPK keys, shifting
// the tail down. Keys are unique (the id part breaks score ties).
template <int TOPK>
__forceinline__ __device__ void topk_insert_key(uint64_t (&t)[TOPK],
                                                 uint64_t key) {
  int pos = TOPK;
  #pragma unroll
  for (int i = 0; i < TOPK; ++i) {
    if (key > t[i] && pos == TOPK) pos = i;
  }
  if (pos < TOPK) {
    #pragma unroll
    for (int i = TOPK - 1; i > pos; --i) t[i] = t[i - 1];
    t[pos] = key;
  }
}

// Merge two descending (best-first) lists into `a`, keeping the TOPK best of
// the union. Standard merge of two sorted lists.
template <int TOPK>
__forceinline__ __device__ void topk_merge_keys(uint64_t (&a)[TOPK],
                                                 const uint64_t (&b)[TOPK]) {
  uint64_t out[TOPK];
  int ia = 0, ib = 0;
  #pragma unroll
  for (int i = 0; i < TOPK; ++i) {
    bool take_a;
    if (ia >= TOPK) {
      take_a = false;
    } else if (ib >= TOPK) {
      take_a = true;
    } else {
      take_a = a[ia] > b[ib];
    }
    if (take_a) {
      out[i] = a[ia];
      ++ia;
    } else {
      out[i] = b[ib];
      ++ib;
    }
  }
  #pragma unroll
  for (int i = 0; i < TOPK; ++i) a[i] = out[i];
}

// A MERGE that only keeps the elements that can still be in the global top-k.
//
// The plain merge above costs TOPK comparisons + TOPK 64-bit shuffles per
// butterfly round.  But after the first few rounds the surviving candidate
// lists are much SHORTER than TOPK: only the first SEG elements of each
// side can be in the global top-k, because the SEG-th best of one side is
// below the SEG-th best of the union.
//
// The trick used here: after the round, keep the SEG best of the merged
// list only.  SEG is the number of elements that are still "alive" --
// tracked with a per-lane counter that is updated by the merge itself.
//
// A cheaper formulation that avoids the counter: the merge already computes
// the merged list; we simply truncate it to the first SEG entries.  The
// number of live entries per lane is tracked implicitly: lane L holds the
// merged list, and the number of live entries is the same on every lane
// after the butterfly (the merge is symmetric), so it can be carried in a
// uniform register and reduced with the butterfly itself.
template <int TOPK, int SEG>
__forceinline__ __device__ void topk_merge_trunc(uint64_t (&a)[TOPK],
                                                  uint64_t (&b)[TOPK],
                                                  int& live) {
  uint64_t out[TOPK];
  int ia = 0, ib = 0;
  int n = 0;
  #pragma unroll
  for (int i = 0; i < TOPK; ++i) {
    bool take_a;
    if (ia >= live) {
      take_a = false;
    } else if (ib >= live) {
      take_a = true;
    } else {
      take_a = a[ia] > b[ib];
    }
    if (take_a) {
      out[i] = a[ia];
      ++ia;
    } else {
      out[i] = b[ib];
      ++ib;
    }
    ++n;
  }
  // keep only the first SEG entries
  #pragma unroll
  for (int i = 0; i < TOPK; ++i) {
    a[i] = (i < SEG) ? out[i] : 0ull;
  }
  // The number of live entries after the merge: min(2*live, TOPK), but at
  // least SEG (the SEG best of the union are always alive).
  live = min(TOPK, max(SEG, 2 * live - TOPK));
}

// ---------------------------------------------------------------------------
// 1. router_gemm_topk:  router GEMM + sigmoid + bias + top-k + renorm
//
// `x` is [M, K] (fp16 or fp32) and `w_gate` is [E, K] (fp16 or fp32), i.e.
// the production `GateLinear` weight; the GEMM is x @ w_gate^T.
//
// The kernel is split over (expert chunk) x (K chunk):
//   grid = (NECHUNK, M, SPLITK), one wave (64 lanes) per CTA.
// Each CTA owns CE experts (one per lane) and a `chunk`-wide slice of K, and
// produces the partial logits of those experts over that slice.
//
// The partial logits are combined by the LAST CTA of each token: it sums the
// SPLITK partials (in a FIXED order -> bit-reproducible), applies sigmoid +
// bias, runs the top-k, and writes the router weights.
//
//   scratch layout: partial[SPLITK][M][E] fp32
//   counter:        counter[M] int32 (zero on entry, reset by the last CTA)
//
// WEIGHT LAYOUT (WT)
//   WT=0: `w_gate` is [E, K] (the production `GateLinear` weight).  Lane `l`
//     owns expert e0+l and streams w_gate[e0+l, k]: the 64 lanes of a wave
//     touch 64 DIFFERENT rows, so every 16B load is its own memory
//     transaction -> the 2.4 MB of gate weights are read at ~50 GB/s.
//   WT=1: `w_gate` is the PACKED layout [nblk, K/8, CE, 8] (fp16), i.e.
//     w_gate[b, kb, l, j] = w_gate[e0 + l, kb*8 + j].  A wave then reads 64
//     CONSECUTIVE 16B chunks (1 KB) per k-block -> the weight stream is
//     fully coalesced, AND the 8 halves of a chunk are the 8 CONSECUTIVE k
//     values of ONE expert, so the dot product is still a `v_dot2` pair
//     chain (the same instruction count as WT=0).
//     The layout is a one-off host-side repack (pack_router_weight_gfx906).
// ---------------------------------------------------------------------------

template <int CE, int XDT, int WDT, int WT>
__global__ void __launch_bounds__(64)
    router_gemm_topk_kernel_gfx906(const void* __restrict__ x,
                                    const void* __restrict__ w_gate,
                                    const float* __restrict__ bias,
                                    float* __restrict__ out_weights,
                                    int32_t* __restrict__ out_ids,
                                    half* __restrict__ out_logits,
                                    float* __restrict__ partial,
                                    int32_t* __restrict__ counter,
                                    const int M, const int E, const int K,
                                    const int SPLITK, const int chunk,
                                    const int nechunk,
                                    const float routed_scaling_factor,
                                    const bool renormalize) {
  extern __shared__ char smem_raw[];
  __shared__ int s_ticket;

  const int echunk = blockIdx.x;
  const int token = blockIdx.y;
  const int s = blockIdx.z;
  const int lane = threadIdx.x;

  const int e_base = echunk * CE;
  const int e = e_base + lane;

  const int k0 = s * chunk;

  float acc = 0.0f;

  if constexpr (WT == 1) {
    // ---- the packed layout: coalesced 1 KB wave loads + dot2 ----
    // The x slice is staged in LDS as half, so the dot2 pair chain works.
    half* s_x = reinterpret_cast<half*>(smem_raw);
    const int nchunk = chunk / 8;
    const half* xrow = reinterpret_cast<const half*>(x) + (int64_t)token * K;
    for (int c = lane; c < nchunk; c += 64) {
      *(uint4*)(&s_x[c * 8]) = *(const uint4*)(xrow + k0 + c * 8);
    }
    __syncthreads();
    if (e < E) {
      // w_gate[b, kb, l, 8]: the k-block base of this CTA's chunk
      const half* wcol = reinterpret_cast<const half*>(w_gate) +
                         ((int64_t)echunk * (K / 8) + k0 / 8) * CE * 8;
      float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      // The loop is LATENCY bound (the CTA is a single wave, so there is no
      // other CTA to hide the HBM latency with), so the weight loads are
      // issued UNROLL deep before they are consumed.
      constexpr int U = 8;
      int kb = 0;
      for (; kb + U <= nchunk; kb += U) {
        uint4 wv[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
          wv[u] = *(const uint4*)(wcol + ((int64_t)(kb + u) * CE + lane) * 8);
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
          union {
            uint4 u;
            half2 h[4];
          } vx, v;
          vx.u = *(const uint4*)(&s_x[(kb + u) * 8]);
          v.u = wv[u];
          #pragma unroll
          for (int i = 0; i < 4; ++i)
            part[i] = __ockl_fdot2(vx.h[i], v.h[i], part[i], true);
        }
      }
      for (; kb < nchunk; ++kb) {
        union {
          uint4 u;
          half2 h[4];
        } vx, vw;
        vx.u = *(const uint4*)(&s_x[kb * 8]);
        vw.u = *(const uint4*)(wcol + ((int64_t)kb * CE + lane) * 8);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          part[i] = __ockl_fdot2(vx.h[i], vw.h[i], part[i], true);
      }
      acc = (part[0] + part[1]) + (part[2] + part[3]);
    }
  } else if constexpr (XDT == 0 && WDT == 0) {
    half* s_x = reinterpret_cast<half*>(smem_raw);
    const half* xrow = reinterpret_cast<const half*>(x) + (int64_t)token * K;
    const int nchunk = chunk / 8;
    for (int c = lane; c < nchunk; c += 64) {
      *(uint4*)(&s_x[c * 8]) = *(const uint4*)(xrow + k0 + c * 8);
    }
    __syncthreads();
    if (e < E) {
      const half* wrow = reinterpret_cast<const half*>(w_gate) + (int64_t)e * K;
      float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll 4
      for (int k = 0; k < chunk; k += 8) {
        union {
          uint4 u;
          half2 h[4];
        } vx, vw;
        vx.u = *(const uint4*)(&s_x[k]);
        vw.u = *(const uint4*)(wrow + k0 + k);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          part[i] = __ockl_fdot2(vx.h[i], vw.h[i], part[i], true);
      }
      acc = (part[0] + part[1]) + (part[2] + part[3]);
    }
  } else {
    // The x slice is kept in LDS as fp32; the weights are converted on the
    // fly when they are fp16.
    float* s_x = reinterpret_cast<float*>(smem_raw);
    const int nchunk = chunk / 4;
    if constexpr (XDT == 0) {
      const half* xrow = reinterpret_cast<const half*>(x) + (int64_t)token * K;
      for (int c = lane; c < nchunk; c += 64) {
        union {
          uint4 u;
          half2 h[4];
        } v;
        v.u = *(const uint4*)(xrow + k0 + c * 4);
        float4 f;
        f.x = __half2float(v.h[0].x);
        f.y = __half2float(v.h[0].y);
        f.z = __half2float(v.h[1].x);
        f.w = __half2float(v.h[1].y);
        *(float4*)(&s_x[c * 4]) = f;
      }
    } else {
      const float* xrow = reinterpret_cast<const float*>(x) + (int64_t)token * K;
      for (int c = lane; c < nchunk; c += 64) {
        *(float4*)(&s_x[c * 4]) = *(const float4*)(xrow + k0 + c * 4);
      }
    }
    __syncthreads();
    if (e < E) {
      if constexpr (WDT == 0) {
        const half* wrow = reinterpret_cast<const half*>(w_gate) + (int64_t)e * K;
        #pragma unroll 4
        for (int k = 0; k < chunk; k += 4) {
          union {
            uint4 u;
            half2 h[4];
          } vw;
          vw.u = *(const uint4*)(wrow + k0 + k);
          float2 f0 = __half22float2(vw.h[0]);
          float2 f1 = __half22float2(vw.h[1]);
          const float* xv = &s_x[k];
          acc += xv[0] * f0.x + xv[1] * f0.y + xv[2] * f1.x + xv[3] * f1.y;
        }
      } else {
        const float* wrow =
            reinterpret_cast<const float*>(w_gate) + (int64_t)e * K;
        #pragma unroll 4
        for (int k = 0; k < chunk; k += 4) {
          const float4 wv = *(const float4*)(wrow + k0 + k);
          const float* xv = &s_x[k];
          acc += xv[0] * wv.x + xv[1] * wv.y + xv[2] * wv.z + xv[3] * wv.w;
        }
      }
    }
  }

  // ---- publish the partial logits ----
  if (e < E) {
    partial[((int64_t)s * M + token) * E + e] = acc;
  }

  // ---- the last CTA of this token combines everything ----
  __threadfence();          // release: publish the partials
  __syncthreads();          // (A) all the CTA's lanes have written
  if (lane == 0) {
    s_ticket = atomicAdd(&counter[token], 1);
  }
  __syncthreads();          // (B) the ticket is visible to the whole CTA
  __threadfence();          // acquire: the other CTAs' partials are visible
  const int ticket = s_ticket;
  const int nctas = nechunk * SPLITK;
  if (ticket != nctas - 1) return;
  // reset for the next launch (the buffer is persistent)
  if (lane == 0) counter[token] = 0;

  // Every lane owns E/64 experts; sum the SPLITK partials (fixed order).
  uint64_t reg[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) reg[i] = 0ull;

  const int nper = (E + 63) / 64;
  for (int j = 0; j < nper; ++j) {
    const int ee = lane + 64 * j;
    if (ee >= E) break;
    float lg = 0.0f;
    for (int ss = 0; ss < SPLITK; ++ss) {
      lg += partial[((int64_t)ss * M + token) * E + ee];
    }
    // The production chain computes the router GEMM in fp16 (the logits are
    // an fp16 tensor), then `logits.sigmoid()` (fp32 math, fp16 result) and
    // `scores + bias` (fp32).  Reproducing that rounding exactly is what
    // makes the SELECTION match the production chain.
    const float lg16 = __half2float(__float2half_rn(lg));
    const float score16 = __half2float(__float2half_rn(sigmoidf32(lg16)));
    const float b = (bias != nullptr) ? bias[ee] : 0.0f;
    if (out_logits != nullptr) out_logits[token * E + ee] = __float2half_rn(lg);
    topk_insert_key<8>(reg, make_key(score16 + b, ee));
  }

  #pragma unroll
  for (int off = 32; off > 0; off >>= 1) {
    uint64_t other[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) other[i] = __shfl_xor(reg[i], off, 64);
    topk_merge_keys<8>(reg, other);
  }

  if (lane != 0) return;

  // The weights use the UNBIASED scores.
  float w[8];
  float sum = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int id = key_id(reg[i]);
    float lg = 0.0f;
    for (int ss = 0; ss < SPLITK; ++ss) {
      lg += partial[((int64_t)ss * M + token) * E + id];
    }
    const float lg16 = __half2float(__float2half_rn(lg));
    w[i] = __half2float(__float2half_rn(sigmoidf32(lg16)));
    sum += w[i];
    out_ids[token * 8 + i] = (int32_t)id;
  }
  const float inv = renormalize ? (1.0f / sum) : 1.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    out_weights[token * 8 + i] = w[i] * inv * routed_scaling_factor;
  }
}

// ---------------------------------------------------------------------------
// 2. moe_gemm1_m9: the DIRECT-INDEXED W4A16 gemm1.
//
// For every (token, slot) pair the router produced, the row
//     out[token*topk + slot, :] = x[token, :] @ dequant(w1[expert])
// is computed, with expert = topk_ids[token, slot].
//
// The output rows are in ROUTING ORDER (token-major, then slot), which is
// exactly the layout `moe_fused2` consumes.
//
// Structure: one CTA per (slot, column block, K chunk).  The CTA's waves
// split K and reduce through LDS, then the CTA DIRECT-STORES the fp16 row:
// every output cell is written exactly once, so `w1_out.zero_()` disappears.
//
// A K-SPLIT across CTAs (SPLITK > 1) is supported: the partial sums go to
// a fp32 scratch and the LAST CTA of each (slot, column block) sums them in
// a FIXED order (bit-reproducible) and stores the fp16 row.
//
// The weight layout is the production repacked W4A16 GPTQ k-first layout:
// b_q_weight[E, K/8, N] int32 (exllama-shuffled nibbles),
// b_scales[E, groups, N] fp16, optional b_qzeros[E, groups, N/8].
// ---------------------------------------------------------------------------

template <int TWAVES, int NPT, int SPLITK>
__global__ void __launch_bounds__(TWAVES * 64)
    moe_gemm1_m9_kernel_gfx906(const half* __restrict__ x,
                                half* __restrict__ out,
                                const uint32_t* __restrict__ b_q_weight,
                                const half* __restrict__ b_scales,
                                const uint32_t* __restrict__ b_qzeros,
                                const int32_t* __restrict__ topk_ids,
                                float* __restrict__ partial,
                                int32_t* __restrict__ counter,
                                const int M, const int TOPK, const int size_n,
                                const int size_k, const int groups,
                                const int chunk,
                                const int nblk,
                                const int expert_weight_stride,
                                const int expert_scales_stride,
                                const int expert_zeros_stride,
                                const int zero_offset) {
  static_assert(NPT == 1 || NPT == 2 || NPT == 4);
  extern __shared__ char smem_raw[];

  __shared__ int s_is_last;

  const int slot = blockIdx.x;                   // row index in [0, M*TOPK)
  const int blk = blockIdx.y;                    // column block
  const int s = blockIdx.z;                      // K chunk
  const int t = threadIdx.x;
  const int w = t / 64;
  const int tl = t % 64;

  const int token = slot / TOPK;
  const int slot_in_tok = slot - token * TOPK;

  // The CTA covers TWAVES * 64 * NPT columns; the waves split the COLUMNS
  // (each wave owns its own columns and streams the whole K for them) and
  // the K-split across CTAs (SPLITK) fills the machine at small M.
  //
  // (An earlier version had the waves split K instead, which left TWAVES-1
  // of the TWAVES waves idle on the columns -- they read the same weights
  // and wrote the same output cells.)
  constexpr int COLS = TWAVES * 64 * NPT;
  const int slice = chunk;
  const int k_start = s * chunk;
  const int offset_k = k_start;
  const int end_k = offset_k + slice;

  const int n = blk * COLS + w * (64 * NPT) + tl * NPT;

  // The activation slice lives in the LDS, 16B aligned (the dot loop reads
  // 8 halves at a time with one ds_read_b128).  It is SHARED by the waves
  // (they all use the same activation row, only the columns differ), so one
  // copy is enough.
  half* block_a = reinterpret_cast<half*>(smem_raw);
  block_a += (reinterpret_cast<uintptr_t>(block_a) & 15) >> 1;

  const int32_t expert_id = topk_ids[token * TOPK + slot_in_tok];

  // ---- stage the activation slice (once, shared by all the waves) ----
  if (w == 0) {
    if (expert_id >= 0) {
      const half* xrow = x + (int64_t)token * size_k;
      for (int pos = tl; pos < slice; pos += 64) {
        block_a[pos] = xrow[offset_k + pos];
      }
    } else {
      for (int pos = tl; pos < slice; pos += 64) {
        block_a[pos] = __float2half_rn(0.0f);
      }
    }
  }
  __syncthreads();

  float acc[NPT];
  #pragma unroll
  for (int i = 0; i < NPT; ++i) acc[i] = 0.0f;

  if (expert_id >= 0 && n < size_n) {
    const uint32_t* expert_weights =
        b_q_weight + (int64_t)expert_id * expert_weight_stride;
    const half* expert_scales =
        b_scales + (int64_t)expert_id * expert_scales_stride;
    const uint32_t* expert_qzeros =
        b_qzeros ? b_qzeros + (int64_t)expert_id * expert_zeros_stride
                 : nullptr;

    half2 z1z16_h[NPT][2], y1y16_h[NPT][2];
    auto refresh_group = [&](int g) {

      const half* sc_row = expert_scales + g * size_n;
      int zeros[NPT];
      if (b_qzeros == nullptr) {
        #pragma unroll
        for (int i = 0; i < NPT; ++i) zeros[i] = 8;
      } else {
        const uint32_t* qz_row = expert_qzeros + g * (size_n / 8);
        uint32_t d = qz_row[n / 8] >> ((n & 0x07) * 4);
        #pragma unroll
        for (int i = 0; i < NPT; ++i) zeros[i] = (int)((d >> (4 * i)) & 0xF);
      }
      #pragma unroll
      for (int i = 0; i < NPT; ++i) {
        prep_zero_scale_fp16((uint32_t)(zeros[i] + zero_offset),
                             sc_row[n + i], z1z16_h[i], y1y16_h[i]);
      }
    };

    // The quantization group of the tile that is about to be CONSUMED is
    // `k / groupsize`.
    //
    // It used to be tracked with a counter that advanced when `k ==
    // nextgroup`, with the check done AFTER `k` had been advanced.  That
    // runs ONE group past the end (the last tile ends exactly at size_k, so
    // the boundary check fires with k == size_k and refreshes the scales of
    // a NON-EXISTENT group) -> an out-of-bounds read of the scale table
    // whose effect depends on the allocator layout (it faults only for some
    // allocations, which is why it survived the parity tests).
    //
    // The check is now done BEFORE the consume and only while `k < k_end`,
    // so the group index is always in [0, groups).
    const int groupsize = size_k / groups;
    int cur_group = offset_k / groupsize;
    int nextgroup = (cur_group + 1) * groupsize;
    refresh_group(cur_group);

    // ---- the K loop, 2-stage software pipeline ----
    // The loop is memory bound: the weights are 4 bits per element and the
    // activation comes from LDS, so what matters is keeping enough loads in
    // flight.  TWO tiles (2 x 32 k-elements = 8 independent 16B loads) are
    // in flight at any time: the load of tile i+1 is issued before the
    // consume of tile i, so the HBM latency overlaps with the dequant + dot
    // work of a whole tile.
    const uint32_t* b_ptr = expert_weights + (offset_k / 8) * size_n + n;
    const int k_end = end_k;
    int k = offset_k;

    uint32_t b_w[2][4][NPT];
    auto load_tile = [&](uint32_t (&dst)[4][NPT], const uint32_t* p) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if constexpr (NPT == 4) {
          uint4 v = *(const uint4*)(p + j * size_n);
          dst[j][0] = v.x; dst[j][1] = v.y; dst[j][2] = v.z; dst[j][3] = v.w;
        } else if constexpr (NPT == 2) {
          uint2 v = *(const uint2*)(p + j * size_n);
          dst[j][0] = v.x; dst[j][1] = v.y;
        } else {
          dst[j][0] = *(const uint32_t*)(p + j * size_n);
        }
      }
    };
    auto consume_tile = [&](const uint32_t (&src)[4][NPT], int kk) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        half2 dq[NPT][4];
        #pragma unroll
        for (int i = 0; i < NPT; ++i)
          dequant_4bit_8_fp16(src[j][i], dq[i], z1z16_h[i], y1y16_h[i]);
        const half* a_ptr = reinterpret_cast<const half*>(
            &block_a[(kk - offset_k) + 8 * j]);
        #pragma unroll
        for (int i = 0; i < NPT; ++i) acc[i] += dot22_8_f(dq[i], a_ptr);
      }
    };

    if (k < k_end) {
      load_tile(b_w[0], b_ptr);
      b_ptr += 4 * size_n;
      int cur = 0;
      while (k < k_end) {
        // advance the quantization group BEFORE the tile is consumed
        if (k >= nextgroup) {
          cur_group = k / groupsize;
          refresh_group(cur_group);
          nextgroup = (cur_group + 1) * groupsize;
        }
        const int k_next = k + 32;
        if (k_next < k_end) {
          load_tile(b_w[1 - cur], b_ptr);
          b_ptr += 4 * size_n;
        }
        consume_tile(b_w[cur], k);
        cur = 1 - cur;
        k = k_next;
      }
    }
  }

  // Each wave owns its own columns, so there is NO cross-wave reduction:
  // the accumulator is already the complete sum for this lane's columns.
  float r[NPT];
  #pragma unroll
  for (int i = 0; i < NPT; ++i) r[i] = acc[i];

  if constexpr (SPLITK == 1) {
    half* o = out + (int64_t)slot * size_n + n;
    if constexpr (NPT == 4) {
      *(half2*)o = __halves2half2(__float2half_rn(r[0]), __float2half_rn(r[1]));
      *(half2*)(o + 2) =
          __halves2half2(__float2half_rn(r[2]), __float2half_rn(r[3]));
    } else if constexpr (NPT == 2) {
      *(half2*)o = __halves2half2(__float2half_rn(r[0]), __float2half_rn(r[1]));
    } else {
      o[0] = __float2half_rn(r[0]);
    }
    return;
  }

  // ---- K-split: publish the partials, the last CTA combines them ----
  // partial layout: [SPLITK][em][nblk][COLS]
  // (COLS = TWAVES * 64 * NPT: the columns of the CTA.  Each wave owns
  // 64*NPT of them.)
  const int col_in_blk = w * (64 * NPT) + tl * NPT;
  const int64_t pstride = (int64_t)gridDim.x * gridDim.y * COLS;
  const int64_t prow_base =
      ((int64_t)slot * gridDim.y + blk) * COLS + col_in_blk;
  {
    float* prow = partial + prow_base + s * pstride;
    #pragma unroll
    for (int i = 0; i < NPT; ++i) prow[i] = r[i];
    __threadfence();        // release the partials
  }
  __syncthreads();          // (A)
  if (w == 0 && tl == 0) {
    const int ticket = atomicAdd(&counter[slot * nblk + blk], 1);
    s_is_last = (ticket == SPLITK - 1);
    if (ticket == SPLITK - 1) counter[slot * nblk + blk] = 0;
  }
  __syncthreads();          // (B)
  __threadfence();          // acquire
  if (w != 0) return;
  if (!s_is_last) return;

  // Sum the SPLITK partials in a fixed order (bit-reproducible).  Each of
  // the TWAVES waves has its own columns, so the last CTA reduces all of
  // them (wave 0 handles the columns of wave 0, ...).
  const float* base = partial + prow_base - col_in_blk;
  #pragma unroll
  for (int ww = 0; ww < TWAVES; ++ww) {
    const int col = ww * (64 * NPT) + tl * NPT;
    float sum[NPT];
    #pragma unroll
    for (int i = 0; i < NPT; ++i) sum[i] = 0.0f;
    for (int ss = 0; ss < SPLITK; ++ss) {
      #pragma unroll
      for (int i = 0; i < NPT; ++i) sum[i] += base[ss * pstride + col + i];
    }
    half* o = out + (int64_t)slot * size_n + blk * COLS + ww * (64 * NPT) +
              tl * NPT;
    if constexpr (NPT == 4) {
      *(half2*)o =
          __halves2half2(__float2half_rn(sum[0]), __float2half_rn(sum[1]));
      *(half2*)(o + 2) =
          __halves2half2(__float2half_rn(sum[2]), __float2half_rn(sum[3]));
    } else if constexpr (NPT == 2) {
      *(half2*)o =
          __halves2half2(__float2half_rn(sum[0]), __float2half_rn(sum[1]));
    } else {
      o[0] = __float2half_rn(sum[0]);
    }
  }
}

// ---------------------------------------------------------------------------
// 3. moe_fused2_m9_res: clamped-swiglu + gemm2 + top-k reduce + residual
//
// Identical to the M2 `moe_fused2_m9_kernel_gfx906` except that the final
// store can add a `residual` row (the shared-expert output `se_out`):
//
//     out[token, n] = reduced[token, n] + residual[token, n]
//
// The residual is added in fp32 and rounded once to fp16 (the production
// `moe_out + se_out` is an fp16 add; the difference is one ulp).
//
//   a          : [em, 2*size_k] fp16  (the gemm1 output, [gate | up])
//   c          : [M, size_n] fp16      (direct-stored)
//   residual   : [M, size_n] fp16 or null
// ---------------------------------------------------------------------------

template <int THREADS, int NPT, int KMAX, int TOPK>
__global__ void __launch_bounds__(THREADS)
    moe_fused2_m9_res_kernel_gfx906(const half* __restrict__ a,
                                     half* __restrict__ c,
                                     const half* __restrict__ residual,
                                     const uint32_t* __restrict__ b_q_weight,
                                     const half* __restrict__ b_scales,
                                     const uint32_t* __restrict__ b_qzeros,
                                     const float* __restrict__ topk_weights,
                                     const int32_t* __restrict__ topk_ids,
                                     const int size_m,   // M (output tokens)
                                     const int size_n,   // gemm2 out N
                                     const int size_k,   // gemm2 contraction K
                                     const int groups,
                                     const int expert_weight_stride,
                                     const int expert_scales_stride,
                                     const int expert_zeros_stride,
                                     const int zero_offset,
                                     const float clamp_limit,  // <=0: no clamp
                                     const float alpha) {
  static_assert(NPT == 1 || NPT == 2 || NPT == 4);
  static_assert(KMAX % 32 == 0 && KMAX >= 32 && KMAX <= 512);
  constexpr int NWAVES = THREADS / 64;
  constexpr int BLOCK_COLS = 64 * NPT;
  constexpr int LDS_PAD = 8;

  const int t = threadIdx.x;
  const int w = t / 64;
  const int tl = t % 64;
  const int token = blockIdx.x;                 // output token row
  const int n = blockIdx.y * BLOCK_COLS + tl * NPT;
  const int a_row_stride = 2 * size_k;          // w1_out row = [gate | up]

  __shared__ half block_a[NWAVES][KMAX + LDS_PAD];
  __shared__ float partial[NWAVES][64][NPT];

  const int groupsize = size_k / groups;
  float total[NPT];
  #pragma unroll
  for (int i = 0; i < NPT; ++i) total[i] = 0.0f;

  for (int base = 0; base < TOPK; base += NWAVES) {
    const int slot_in_tok = base + w;
    const bool active = slot_in_tok < TOPK;
    const int32_t expert_id = active ? topk_ids[token * TOPK + slot_in_tok] : -1;
    const bool use = active && expert_id >= 0;
    const int64_t slot = (int64_t)token * TOPK + slot_in_tok;

    // --- activation: this slot's clamped swiglu(gate)*up, this wave only ---
    half* act_row = block_a[w];
    if (use) {
      const half* g_ptr = a + slot * a_row_stride;
      #pragma unroll
      for (int pos = tl; pos < KMAX; pos += 64) {
        if (pos < size_k) {
          act_row[pos] = swiglu_clamp(g_ptr[pos], g_ptr[pos + size_k],
                                      clamp_limit, alpha);
        }
      }
    } else {
      #pragma unroll
      for (int pos = tl; pos < KMAX; pos += 64) {
        if (pos < size_k) act_row[pos] = __float2half_rn(0.0f);
      }
    }
    __syncthreads();

    // --- gemm2: this wave streams the whole K for its slot ---
    float acc[NPT];
    #pragma unroll
    for (int i = 0; i < NPT; ++i) acc[i] = 0.0f;

    if (use) {
      const uint32_t* expert_weights =
          b_q_weight + (int64_t)expert_id * expert_weight_stride;
      const half* expert_scales =
          b_scales + (int64_t)expert_id * expert_scales_stride;
      const uint32_t* expert_qzeros =
          b_qzeros ? b_qzeros + (int64_t)expert_id * expert_zeros_stride
                   : nullptr;

      half2 z1z16_h[NPT][2], y1y16_h[NPT][2];
      auto refresh_group = [&](int g) {
        const half* sc_row = expert_scales + g * size_n;
        int zeros[NPT];
        if (b_qzeros == nullptr) {
          #pragma unroll
          for (int i = 0; i < NPT; ++i) zeros[i] = 8;
        } else {
          const uint32_t* qz_row = expert_qzeros + g * (size_n / 8);
          uint32_t d = qz_row[n / 8] >> ((n & 0x07) * 4);
          #pragma unroll
          for (int i = 0; i < NPT; ++i) zeros[i] = (int)((d >> (4 * i)) & 0xF);
        }
        #pragma unroll
        for (int i = 0; i < NPT; ++i) {
          prep_zero_scale_fp16((uint32_t)(zeros[i] + zero_offset),
                               sc_row[n + i], z1z16_h[i], y1y16_h[i]);
        }
      };
      refresh_group(0);

      const uint32_t* b_ptr = expert_weights + n;
      int group = 0;
      int nextgroup = groupsize;
      #pragma unroll 1
      for (int k = 0; k < size_k; k += 32) {
        if (k == nextgroup) {
          group++;
          nextgroup += groupsize;
          refresh_group(group);
        }
        uint32_t b_w[4][NPT];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          if constexpr (NPT == 4) {
            uint4 v = *(const uint4*)(b_ptr + j * size_n);
            b_w[j][0] = v.x; b_w[j][1] = v.y; b_w[j][2] = v.z; b_w[j][3] = v.w;
          } else if constexpr (NPT == 2) {
            uint2 v = *(const uint2*)(b_ptr + j * size_n);
            b_w[j][0] = v.x; b_w[j][1] = v.y;
          } else {
            b_w[j][0] = *(const uint32_t*)(b_ptr + j * size_n);
          }
        }
        b_ptr += 4 * size_n;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          half2 dq[NPT][4];
          #pragma unroll
          for (int i = 0; i < NPT; ++i)
            dequant_4bit_8_fp16(b_w[j][i], dq[i], z1z16_h[i], y1y16_h[i]);
          const half* a_ptr = reinterpret_cast<const half*>(&act_row[k + 8 * j]);
          #pragma unroll
          for (int i = 0; i < NPT; ++i) acc[i] += dot22_8_f(dq[i], a_ptr);
        }
      }
    }

    // --- top-k reduce: router weight in, cross-wave LDS sum ---
    const float tw =
        (use && topk_weights != nullptr) ? topk_weights[token * TOPK + slot_in_tok]
                                         : 1.0f;
    #pragma unroll
    for (int i = 0; i < NPT; ++i) partial[w][tl][i] = acc[i] * tw;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < NPT; ++i) {
      float r = 0.0f;
      #pragma unroll
      for (int ww = 0; ww < NWAVES; ++ww) r += partial[ww][tl][i];
      total[i] += r;
    }
    __syncthreads();   // next round rewrites block_a / partial
  }

  if (w != 0) return;
  half* out = c + (int64_t)token * size_n + n;
  // The residual (the shared-expert output `se_out`) is added in fp32 and
  // rounded once to fp16.  The production chain does the add in fp16, so
  // this differs by at most one ulp.
  if (residual == nullptr) {
    if constexpr (NPT == 4) {
      *(half2*)out = __halves2half2(__float2half_rn(total[0]),
                                    __float2half_rn(total[1]));
      *(half2*)(out + 2) = __halves2half2(__float2half_rn(total[2]),
                                          __float2half_rn(total[3]));
    } else if constexpr (NPT == 2) {
      *(half2*)out = __halves2half2(__float2half_rn(total[0]),
                                    __float2half_rn(total[1]));
    } else {
      out[0] = __float2half_rn(total[0]);
    }
    return;
  }
  const half* res = residual + (int64_t)token * size_n + n;
  if constexpr (NPT == 4) {
    const float2 r01 = __half22float2(*(const half2*)res);
    const float2 r23 = __half22float2(*(const half2*)(res + 2));
    *(half2*)out = __halves2half2(
        __float2half_rn(total[0] + r01.x), __float2half_rn(total[1] + r01.y));
    *(half2*)(out + 2) = __halves2half2(
        __float2half_rn(total[2] + r23.x), __float2half_rn(total[3] + r23.y));
  } else if constexpr (NPT == 2) {
    const float2 r01 = __half22float2(*(const half2*)res);
    *(half2*)out = __halves2half2(
        __float2half_rn(total[0] + r01.x), __float2half_rn(total[1] + r01.y));
  } else {
    out[0] = __float2half_rn(total[0] + __half2float(res[0]));
  }
}

}  // namespace m6_moe

// ---------------------------------------------------------------------------
// persistent scratch buffers (device memory allocated OUTSIDE the torch
// allocator so that a HIP-graph capture cannot invalidate the pointers).
// ---------------------------------------------------------------------------

namespace {

struct Scratch {
  at::Tensor t;
  size_t bytes = 0;
};

std::map<std::string, Scratch>& scratch_map() {
  static std::map<std::string, Scratch> m;
  return m;
}

// The scratch buffers are allocated with the TORCH allocator (not hipMalloc):
// hipMalloc/hipFree bypasses the caching allocator, so a hipFree could hand
// memory that the allocator still believes it owns (and the caching
// allocator's stream-association rules do not apply to a raw hipMalloc).
// A torch tensor also keeps the pointer stable across a graph capture.
void* get_scratch(const std::string& key, size_t bytes, bool zero,
                  const at::TensorOptions& opts) {
  Scratch& s = scratch_map()[key];
  if (s.bytes < bytes) {
    s.t = at::empty({(int64_t)bytes}, opts.dtype(at::kByte));
    s.bytes = bytes;
    if (zero) s.t.zero_();
  }
  return s.t.data_ptr();
}

int env_int(const char* name, int def) {
  const char* e = getenv(name);
  return e ? atoi(e) : def;
}

}  // namespace

// The router kernel can read the gate weight in two layouts:
//   WT=0: [E, K]               (the production `GateLinear` weight)
//   WT=1: [nblk, K, CE]        (the blocked-transposed layout, coalesced)
// The repack is a one-off host-side operation; the packed tensor is passed
// in explicitly (it must NOT be redone per launch: it is 2.4 MB of copies,
// and inside a HIP graph it would be replayed every step).
at::Tensor pack_router_weight_gfx906(const at::Tensor& w_gate, int64_t CE) {
  TORCH_CHECK(w_gate.dim() == 2, "w_gate must be 2D [E, K]");
  TORCH_CHECK(CE > 0 && CE <= 64, "CE must be in (0, 64]");
  const int E = (int)w_gate.size(0);
  const int K = (int)w_gate.size(1);
  TORCH_CHECK(K % 8 == 0, "K must be a multiple of 8");
  const int nblk = (E + CE - 1) / CE;
  auto w = w_gate.to(at::kHalf).contiguous();
  auto out = at::zeros({nblk, K / 8, CE, 8}, w.options());
  for (int b = 0; b < nblk; ++b) {
    const int e0 = b * CE;
    const int ce = (int)std::min<int64_t>(CE, E - e0);
    // [CE, K] -> [K/8, CE, 8]
    out[b].narrow(1, 0, ce).copy_(
        w.narrow(0, e0, ce).reshape({ce, K / 8, 8}).permute({1, 0, 2}));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Python entry points
// ---------------------------------------------------------------------------

// router_gemm_topk_gfx906(x, w_gate, e_bias, topk, routed_scaling_factor,
//                          renormalize) -> (weights [M, topk] fp32, ids int32)
std::tuple<at::Tensor, at::Tensor> router_gemm_topk_gfx906(const at::Tensor& x,
                                                 const at::Tensor& w_gate,
                                                 const at::Tensor& e_bias,
                                                 int64_t topk,
                                                 double routed_scaling_factor,
                                                 bool renormalize,
                                                 c10::optional<at::Tensor> logits_opt,
                                                 int64_t num_experts) {
  TORCH_CHECK(x.is_cuda(), "x must be a HIP tensor");
  TORCH_CHECK(w_gate.is_cuda(), "w_gate must be a HIP tensor");
  TORCH_CHECK(x.dim() == 2, "x must be 2D");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat,
              "x must be half or float");
  TORCH_CHECK(topk == 8, "this prototype is specialised for topk == 8");

  // `w_gate` is either the production [E, K] weight (WT=0) or the packed
  // [nblk, K, CE] layout (WT=1).  The packed layout is the fast one.
  int wt = 0;
  int CE = 64;
  int E = 0;
  int K = 0;
  const int M = (int)x.size(0);
  if (w_gate.dim() == 4) {
    wt = 1;
    CE = (int)w_gate.size(2);
    K = (int)w_gate.size(1) * 8;
    // The packed layout is padded to a multiple of CE, so the true expert
    // count has to be passed in (the padded experts must not be selected).
    E = (num_experts > 0) ? (int)num_experts : (int)w_gate.size(0) * CE;
    TORCH_CHECK(E > 0 && E <= (int)w_gate.size(0) * CE,
                "num_experts is out of range for the packed weight");
    TORCH_CHECK(w_gate.scalar_type() == at::kHalf,
                "the packed gate weight must be half");
    TORCH_CHECK(w_gate.is_contiguous(), "the packed gate weight must be "
                                       "contiguous");
  } else {
    TORCH_CHECK(w_gate.dim() == 2, "w_gate must be 2D [E, K] or 4D "
                                  "[nblk, K/8, CE, 8]");
    TORCH_CHECK(w_gate.scalar_type() == at::kHalf ||
                    w_gate.scalar_type() == at::kFloat,
                "w_gate must be half or float");
    E = (int)w_gate.size(0);
    K = (int)w_gate.size(1);
  }
  TORCH_CHECK((int)x.size(1) == K, "x and w_gate must share K");
  TORCH_CHECK(E > 0 && E <= 4096, "E out of range");
  TORCH_CHECK(K % 8 == 0, "K must be a multiple of 8");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();

  auto weights = at::empty({M, topk}, x.options().dtype(at::kFloat));
  auto ids = at::empty({M, topk}, x.options().dtype(at::kInt));
  at::Tensor logits;
  if (logits_opt.has_value() && logits_opt->numel() > 0) {
    logits = *logits_opt;
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kHalf &&
                    (int)logits.size(0) == M && (int)logits.size(1) == E,
                "the logits output must be [M, E] half on the GPU");
  } else {
    logits = at::empty({0}, x.options().dtype(at::kHalf));
  }

  const float* bias_ptr =
      (e_bias.defined() && e_bias.numel() > 0) ? e_bias.data_ptr<float>()
                                               : nullptr;
  if (bias_ptr != nullptr) {
    TORCH_CHECK(e_bias.scalar_type() == at::kFloat, "e_bias must be float32");
    TORCH_CHECK(e_bias.numel() == E, "e_bias must have E elements");
  }

  // Tile choice: CE experts per CTA (one per lane) and a K-split.
  // The measured optimum (MI50, E=288, K=4096, min of 40 iters):
  //   M=1 -> 49.2 us (CE=64, SPLITK=8);  M=3 -> 61.8 us (CE=64, SK=4/8)
  //   M=5 -> 74.2 us (CE=64, SPLITK=4);  M=9 -> 101.3 us (CE=64, SK=8)
  if (wt == 1) {
    TORCH_CHECK(CE == 8 || CE == 16 || CE == 24 || CE == 32 || CE == 48 ||
                    CE == 64,
                "the packed CE must be one of 8/16/24/32/48/64");
  } else {
    CE = env_int("M6_ROUTER_CE", 64);
  }
  const int nechunk = (E + CE - 1) / CE;
  TORCH_CHECK(CE <= 64, "M6_ROUTER_CE must be <= 64");
  int splitk = env_int("M6_ROUTER_SPLITK", 8);
  while (splitk > 1 && (K / splitk) % 8 != 0) splitk >>= 1;
  const int chunk = K / splitk;

  // Scratch: the per-chunk partial logits + the per-token counter.  The
  // counter lives in its OWN buffer: the partial buffer's size depends on M,
  // so sharing the allocation would place the counter at a different offset
  // for every M (and a stale counter would leave the router output
  // uninitialised).  The counter is reset to 0 by the last CTA of each
  // token, so the buffer stays all-zero between launches.
  const size_t part_bytes = (size_t)splitk * M * E * sizeof(float);
  const size_t cnt_bytes = (size_t)M * sizeof(int32_t);
  float* partial = (float*)get_scratch("router_partial", part_bytes, true,
                                       x.options().dtype(at::kFloat));
  int32_t* counter = (int32_t*)get_scratch("router_counter", cnt_bytes, true,
                                            x.options().dtype(at::kInt));

  const int xdt = (x.scalar_type() == at::kHalf) ? 0 : 1;
  const int wdt = (wt == 1) ? 0 : ((w_gate.scalar_type() == at::kHalf) ? 0 : 1);
  const void* w_ptr = w_gate.data_ptr();
  const size_t smem =
      (wt == 1) ? (size_t)chunk * sizeof(half)
                : ((xdt == 0 && wdt == 0) ? (size_t)chunk * sizeof(half)
                                          : (size_t)chunk * sizeof(float));

  dim3 grid(nechunk, M, splitk);
#define LAUNCH_RT(CE_, XDT_, WDT_, WT_)                                 \
  m6_moe::router_gemm_topk_kernel_gfx906<CE_, XDT_, WDT_, WT_>         \
      <<<grid, 64, smem, stream>>>(                                    \
          x.data_ptr(), w_ptr, bias_ptr,                              \
          weights.data_ptr<float>(), ids.data_ptr<int32_t>(),          \
          logits.numel() > 0 ? (half*)logits.data_ptr() : nullptr,    \
          partial,                                                    \
          counter, M, E, K, splitk, chunk, nechunk,                    \
          (float)routed_scaling_factor, renormalize)

#define LAUNCH_RT_WT(CE_, XDT_, WDT_)          \
  {                                            \
    if (wt == 1) {                             \
      LAUNCH_RT(CE_, XDT_, WDT_, 1);           \
    } else {                                   \
      LAUNCH_RT(CE_, XDT_, WDT_, 0);           \
    }                                          \
  }

#define LAUNCH_RT_W(CE_)                    \
  {                                         \
    if (xdt == 0 && wdt == 0) {             \
      LAUNCH_RT_WT(CE_, 0, 0);              \
    } else if (xdt == 0 && wdt == 1) {      \
      LAUNCH_RT_WT(CE_, 0, 1);              \
    } else if (xdt == 1 && wdt == 0) {      \
      LAUNCH_RT_WT(CE_, 1, 0);              \
    } else {                                \
      LAUNCH_RT_WT(CE_, 1, 1);              \
    }                                       \
  }

  switch (CE) {
    case 8: LAUNCH_RT_W(8); break;
    case 16: LAUNCH_RT_W(16); break;
    case 24: LAUNCH_RT_W(24); break;
    case 32: LAUNCH_RT_W(32); break;
    case 48: LAUNCH_RT_W(48); break;
    case 64: LAUNCH_RT_W(64); break;
    default:
      TORCH_CHECK(false, "M6_ROUTER_CE must be one of 8/16/24/32/48/64");
  }
#undef LAUNCH_RT_W
#undef LAUNCH_RT_WT
#undef LAUNCH_RT
  return {weights, ids};
}

// moe_gemm1_m9_gfx906(x, w1, w1_s, w1_zp, topk_ids, out=None)
//   x       : [M, K] fp16
//   w1      : [E, K/8, N] int32 (the repacked W4A16 GPTQ k-first layout)
//   w1_s    : [E, groups, N] fp16
//   w1_zp   : [E, groups, N/8] int32 or empty (symmetric)
//   topk_ids: [M, topk] int32
//   -> out [M*topk, N] fp16 (routing order)
at::Tensor moe_gemm1_m9_gfx906(const at::Tensor& x, const at::Tensor& w1,
                               const at::Tensor& w1_s, const at::Tensor& w1_zp,
                               const at::Tensor& topk_ids,
                               c10::optional<at::Tensor> out_opt) {
  TORCH_CHECK(x.is_cuda() && w1.is_cuda(), "tensors must be HIP tensors");
  TORCH_CHECK(x.dim() == 2, "x must be 2D");
  TORCH_CHECK(w1.dim() == 3, "w1 must be 3D [E, K/8, N]");
  TORCH_CHECK(w1_s.dim() == 3, "w1_s must be 3D");
  TORCH_CHECK(x.scalar_type() == at::kHalf, "x must be half");
  TORCH_CHECK(w1.scalar_type() == at::kInt, "w1 must be int32");
  TORCH_CHECK(w1_s.scalar_type() == at::kHalf, "w1_s must be half");
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt, "topk_ids must be int32");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

  const int M = (int)x.size(0);
  const int TOPK = (int)topk_ids.size(1);
  const int size_k = (int)x.size(1);
  const int size_n = (int)w1.size(2);
  const int groups = (int)w1_s.size(1);
  const int em = M * TOPK;

  TORCH_CHECK((int)w1.size(1) * 8 == size_k, "w1 K mismatch");
  TORCH_CHECK((int)topk_ids.size(0) == M, "topk_ids rows must match x");
  TORCH_CHECK(size_k % 32 == 0 && (size_k / groups) % 32 == 0,
              "size_k must be a multiple of 32 and the group size too");
  const bool has_zp = w1_zp.numel() > 0;
  if (has_zp) {
    TORCH_CHECK(w1_zp.dim() == 3 && (int)w1_zp.size(2) * 8 == size_n,
                "w1_zp must be [E, groups, N/8]");
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();

  at::Tensor out = out_opt.has_value()
                       ? *out_opt
                       : at::empty({em, size_n}, x.options());
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kHalf &&
                  (int)out.size(0) == em && (int)out.size(1) == size_n,
              "the output tensor must be [M*topk, N] half on the GPU");

  const int expert_weight_stride = (int)(w1.size(1) * w1.size(2));
  const int expert_scales_stride = (int)(w1_s.size(1) * w1_s.size(2));
  const int expert_zeros_stride =
      has_zp ? (int)(w1_zp.size(1) * w1_zp.size(2)) : 0;
  const uint32_t* qzeros_ptr =
      has_zp ? (const uint32_t*)w1_zp.data_ptr<int32_t>() : nullptr;

  // Tile choice: TWAVES (waves per CTA, splitting the COLUMNS), NPT
  // (columns per lane) and a K-split across CTAs (SPLITK).
  //
  // The measured optimum (MI50, E=288, K=4096, N=1024, min of 40 iters):
  //   M=1  -> 56.8 us  (W=1, NPT=2, SPLITK=8)
  //   M=3  -> 112.7 us (W=1, NPT=2, SPLITK=4)
  //   M=5  -> 169.0 us (W=4, NPT=2, SPLITK=8)
  //   M=9  -> 288.9 us (W=8, NPT=2, SPLITK=8)
  // NPT=2 (an 8B weight load per lane) wins everywhere: the kernel is
  // bandwidth bound, and the 16B load of NPT=4 costs 2x the registers for
  // no extra bandwidth.
  // The K-split is what fills the machine at small M: without it the CTA
  // count is only M*topk*size_n/(TWAVES*64*NPT), i.e. 32 CTAs at M=1.
  const int twaves = env_int("M6_GEMM1_WAVES", 4);
  const int npt = env_int("M6_GEMM1_NPT", 2);
  int splitk = env_int("M6_GEMM1_SPLITK", 8);
  TORCH_CHECK(twaves == 1 || twaves == 2 || twaves == 4 || twaves == 8,
              "M6_GEMM1_WAVES must be 1/2/4/8");
  TORCH_CHECK(npt == 1 || npt == 2 || npt == 4, "M6_GEMM1_NPT must be 1/2/4");
  const int cols = twaves * 64 * npt;
  TORCH_CHECK(size_n % cols == 0, "size_n must be a multiple of the tile");
  const int nblk = size_n / cols;

  while (splitk > 1 && ((size_k / splitk) % (32 * twaves) != 0 ||
                         (size_k / splitk) < 32))
    splitk >>= 1;
  const int chunk = size_k / splitk;

  float* partial = nullptr;
  int32_t* counter = nullptr;
  if (splitk > 1) {
    // partial layout: [SPLITK][em][nblk][size_n]
    const size_t part_bytes =
        (size_t)splitk * em * nblk * cols * sizeof(float);
    const size_t cnt_bytes = (size_t)em * nblk * sizeof(int32_t);
    partial = (float*)get_scratch("gemm1_partial", part_bytes, true,
                                   x.options().dtype(at::kFloat));
    counter = (int32_t*)get_scratch("gemm1_counter", cnt_bytes, true,
                                    x.options().dtype(at::kInt));
  }

  const size_t smem = (size_t)(((chunk + 8) & ~7) + 8) * sizeof(half);
  dim3 grid(em, nblk, splitk);

#define LAUNCH_G1(TW_, NP_, SK_)                                            \
  m6_moe::moe_gemm1_m9_kernel_gfx906<TW_, NP_, SK_>          \
      <<<grid, TW_ * 64, smem, stream>>>(                                 \
          (const half*)x.data_ptr(), (half*)out.data_ptr(),                \
          (const uint32_t*)w1.data_ptr<int32_t>(),                        \
          (const half*)w1_s.data_ptr(), qzeros_ptr,                        \
          topk_ids.data_ptr<int32_t>(), partial, counter, M, TOPK, size_n, \
          size_k, groups, chunk, nblk, expert_weight_stride,               \
          expert_scales_stride, expert_zeros_stride, 0)

#define LAUNCH_G1_SK(TW_, NP_)                     \
  {                                                \
    if (splitk == 1) {                             \
      LAUNCH_G1(TW_, NP_, 1);                      \
    } else if (splitk == 2) {                      \
      LAUNCH_G1(TW_, NP_, 2);                      \
    } else if (splitk == 4) {                      \
      LAUNCH_G1(TW_, NP_, 4);                      \
    } else if (splitk == 8) {                      \
      LAUNCH_G1(TW_, NP_, 8);                      \
    } else {                                       \
      TORCH_CHECK(false, "unsupported M6_GEMM1_SPLITK"); \
    }                                              \
  }

#define LAUNCH_G1_T(TW_)                     \
  {                                         \
    if (npt == 1) {                         \
      LAUNCH_G1_SK(TW_, 1);                  \
    } else if (npt == 2) {                  \
      LAUNCH_G1_SK(TW_, 2);                  \
    } else {                                \
      LAUNCH_G1_SK(TW_, 4);                  \
    }                                       \
  }

  switch (twaves) {
    case 1: LAUNCH_G1_T(1); break;
    case 2: LAUNCH_G1_T(2); break;
    case 4: LAUNCH_G1_T(4); break;
    case 8: LAUNCH_G1_T(8); break;
    default:
      TORCH_CHECK(false, "M6_GEMM1_WAVES must be 1/2/4/8");
  }
#undef LAUNCH_G1_T
#undef LAUNCH_G1_SK
#undef LAUNCH_G1
  return out;
}

// moe_fused2_m9_res_gfx906(a, w2, w2_s, w2_zp, topk_w, topk_ids,
//                           act_limit, act_alpha, residual=None, out=None)
//   a        : [M*topk, 2*size_k] fp16 (the gemm1 output, [gate | up])
//   w2       : [E, size_k/8, size_n] int32
//   residual : [M, size_n] fp16 or none (the shared-expert output)
//   -> out [M, size_n] fp16
at::Tensor moe_fused2_m9_res_gfx906(const at::Tensor& a,
                                    const at::Tensor& w2,
                                    const at::Tensor& w2_s,
                                    const at::Tensor& w2_zp,
                                    const at::Tensor& topk_w,
                                    const at::Tensor& topk_ids, double act_limit,
                                    double act_alpha,
                                    c10::optional<at::Tensor> residual_opt,
                                    c10::optional<at::Tensor> out_opt) {
  TORCH_CHECK(a.is_cuda() && w2.is_cuda(), "tensors must be HIP tensors");
  TORCH_CHECK(a.dim() == 2, "a must be 2D");
  TORCH_CHECK(w2.dim() == 3, "w2 must be 3D");
  TORCH_CHECK(w2_s.dim() == 3, "w2_s must be 3D");
  TORCH_CHECK(a.scalar_type() == at::kHalf, "a must be half");
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt, "topk_ids must be int32");
  TORCH_CHECK(topk_w.scalar_type() == at::kFloat, "topk_w must be float32");
  TORCH_CHECK(a.is_contiguous(), "a must be contiguous");

  const int64_t w_k = w2.size(1) * 8;
  const int M = (int)topk_ids.size(0);
  const int TOPK = (int)topk_ids.size(1);
  const int size_k = (int)w_k;
  const int size_n = (int)w2.size(2);
  const int groups = (int)w2_s.size(1);
  const int em = M * TOPK;

  TORCH_CHECK((int)a.size(0) == em, "a must have M*topk rows");
  TORCH_CHECK((int)a.size(1) == 2 * size_k, "a must be [em, 2*size_k]");
  TORCH_CHECK(size_k <= 512 && size_k % 32 == 0 && size_k >= 32,
              "size_k must be in [32, 512] and a multiple of 32");
  TORCH_CHECK(groups > 0 && (size_k / groups) % 32 == 0,
              "the quantization group size must be a multiple of 32");
  TORCH_CHECK((int)w2_s.size(2) == size_n, "scales N mismatch");
  const bool has_zp = w2_zp.numel() > 0;
  if (has_zp) {
    TORCH_CHECK(w2_zp.dim() == 3 && (int)w2_zp.size(2) * 8 == size_n,
                "w2_zp must be [E, groups, N/8]");
  }
  TORCH_CHECK(TOPK == 8, "this prototype is specialised for topk == 8");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
  auto stream = at::cuda::getCurrentCUDAStream();

  at::Tensor out = out_opt.has_value()
                       ? *out_opt
                       : at::empty({M, size_n}, a.options());
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kHalf &&
                  (int)out.size(0) == M && (int)out.size(1) == size_n,
              "the output tensor must be [M, size_n] half on the GPU");

  const half* residual_ptr = nullptr;
  if (residual_opt.has_value() && residual_opt->numel() > 0) {
    const at::Tensor& res = *residual_opt;
    TORCH_CHECK(res.is_cuda() && res.scalar_type() == at::kHalf &&
                    (int)res.size(0) == M && (int)res.size(1) == size_n,
                "the residual must be [M, size_n] half on the GPU");
    residual_ptr = (const half*)res.data_ptr();
  }

  const int expert_weight_stride = (int)(w2.size(1) * w2.size(2));
  const int expert_scales_stride = (int)(w2_s.size(1) * w2_s.size(2));
  const int expert_zeros_stride =
      has_zp ? (int)(w2_zp.size(1) * w2_zp.size(2)) : 0;
  const uint32_t* qzeros_ptr =
      has_zp ? (const uint32_t*)w2_zp.data_ptr<int32_t>() : nullptr;

  // Tile choice (measured, MI50, E=288, K2=512, N2=4096, min of 40 iters):
  //   M=1 -> 37.0 us  (512 threads, NPT=1)
  //   M=3 -> 51.0 us  (512 threads, NPT=4)
  //   M=5 -> 81.6 us  (256 threads, NPT=2)
  //   M=9 -> 143.8 us (128 threads, NPT=2)
  // The CTA count is M * N2/(64*NPT): at M=9 the narrow tile (NPT=2, 128
  // threads) gives 9*32 = 288 CTAs, which fills the 60 CUs far better than
  // the wide tile (9*16 = 144 CTAs) -- that is exactly the M=9 shortfall
  // the M2 milestone reported.
  int def_threads = 512;
  int def_npt = 4;
  if (M == 1) {
    def_threads = 512; def_npt = 1;
  } else if (M == 3) {
    def_threads = 512; def_npt = 4;
  } else if (M <= 5) {
    def_threads = 256; def_npt = 2;
  } else {
    def_threads = 128; def_npt = 2;
  }
  const int threads = env_int("M6_FUSED2_THREADS", def_threads);
  const int npt = env_int("M6_FUSED2_NPT", def_npt);
  constexpr int KMAX = 512;
  TORCH_CHECK(size_n % (64 * npt) == 0, "size_n % (64*npt) must be 0");

#define LAUNCH_F2(TH, NP)                                                  \
  {                                                                       \
    dim3 block(TH);                                                       \
    dim3 grid(M, size_n / (64 * NP));                                     \
    m6_moe::moe_fused2_m9_res_kernel_gfx906<TH, NP, KMAX, 8>             \
        <<<grid, block, 0, stream>>>(                                     \
            (const half*)a.data_ptr(), (half*)out.data_ptr(),             \
            residual_ptr,                                                 \
            (const uint32_t*)w2.data_ptr<int32_t>(),                     \
            (const half*)w2_s.data_ptr(), qzeros_ptr,                     \
            topk_w.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),       \
            M, size_n, size_k, groups, expert_weight_stride,              \
            expert_scales_stride, expert_zeros_stride, 0,                 \
            (float)act_limit, (float)act_alpha);                          \
  }

#define LAUNCH_F2_T(TH)                 \
  {                                     \
    if (npt == 1) {                     \
      LAUNCH_F2(TH, 1);                 \
    } else if (npt == 2) {              \
      LAUNCH_F2(TH, 2);                 \
    } else {                            \
      LAUNCH_F2(TH, 4);                 \
    }                                   \
  }

  switch (threads) {
    case 128: LAUNCH_F2_T(128); break;
    case 256: LAUNCH_F2_T(256); break;
    case 512: LAUNCH_F2_T(512); break;
    default:
      TORCH_CHECK(false, "M6_FUSED2_THREADS must be 128/256/512");
  }
#undef LAUNCH_F2_T
#undef LAUNCH_F2
  return out;
}

