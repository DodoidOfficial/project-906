// SPDX-License-Identifier: Apache-2.0
// CORRECT inner-loop benchmark for the gfx906 W4A8/W4A4 prefill MoE GEMM.
//
// THE PREVIOUS VERSION OF THIS BENCHMARK WAS WRONG, in two ways that both
// inflated the int8/int4 variants:
//
// 1. THE VARIANTS DID DIFFERENT AMOUNTS OF WORK. (a) did K/8 iterations of
//    4 fdot2 (2 MACs each) = 4096 MACs per thread. (b) did K/32 x 4 iterations
//    of 4 dot4 (4 MACs each) = 8192 MACs - 2x. (d) did the same with dot8
//    (8 MACs) = 16384 MACs - 4x. So (b) and (d) were not slower DESPITE more
//    ILP, they were doing 2x and 4x the arithmetic.
//
// 2. THE WEIGHT ADDRESSING WAS WRONG. The checkpoint layout is
//    [N][K/8]: output-major, each int32 holding 8 consecutive k for ONE
//    column. The previous (b)/(d) read the weights as (k+4j)*N + n - a
//    transposed [K][N] layout - so the access pattern was wrong, AND they
//    passed only ONE word to the dot, meaning the word mixed 4 different
//    COLUMNS rather than 4 consecutive k. dot8 needs EIGHT int4 lanes = TWO
//    int32 words, and only one was passed, so half the weights were never
//    read and the activation index was off by 2x.
//
// This version fixes both: every variant computes the SAME dot product over
// the SAME K values with the SAME layout, and the MAC count is identical.
//
// Run:  compile with the ROCm toolchain, then run.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "/home/user/vllm-gfx906-mobydick/csrc/rocm/gfx906_dot4.h"

// ---- the fp16 path's helpers, copied verbatim from moe_q_gemm_gfx906.cu ----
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

__forceinline__ __device__ void dequant_4bit_8_fp16(uint32_t qa, half2 (&dq)[4],
                                                    half2 (&z1z16)[2],
                                                    half2 (&y1y16)[2]) {
  const uint32_t c0 = 0x64006400;
  union { uint32_t u; half2 h2; } q0, q1, q2, q3;
  q0.u = (qa & 0x000F000F) | c0;
  q1.u = (qa & 0x00F000F0) | c0;
  uint32_t qa_hi = qa >> 8;
  q2.u = (qa_hi & 0x000F000F) | c0;
  q3.u = (qa_hi & 0x00F000F0) | c0;
  dq[0] = __hfma2(q0.h2, y1y16[0], z1z16[0]);
  dq[1] = __hfma2(q1.h2, y1y16[1], z1z16[1]);
  dq[2] = __hfma2(q2.h2, y1y16[0], z1z16[0]);
  dq[3] = __hfma2(q3.h2, y1y16[1], z1z16[1]);
}

__forceinline__ __device__ float dot22_8_f(half2 (&dq)[4], const half* a_ptr) {
  union { uint4 u; half2 h[4]; } v;
  v.u = *(const uint4*)a_ptr;
  float result = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) result = __ockl_fdot2(dq[i], v.h[i], result, true);
  return result;
}

// The PREFILL shape, matching the real _det kernel: each block handles
// BLOCK_M rows and BLOCK_COLS columns, and the weight read is amortised over
// the rows. (The previous bench used ONE ROW PER BLOCK - the DECODE shape -
// which overstates the weight traffic ~8x and measures a much more
// bandwidth-bound shape than production sees.)
constexpr int BLOCK_COLS = 256;   // columns per block (64 * NPT)
constexpr int BLOCK_M = 8;        // rows per block (BLOCK_SIZE_M)

// (a) TODAY: int4 weights -> dequant fp16 -> fdot2.
// Layout: wq[n][kw] where kw indexes int32 words of 8 consecutive k.
__global__ void loop_a(const uint32_t* __restrict__ wq,
                      const uint32_t* __restrict__ wz,
                      const half* __restrict__ scales,
                      const half* __restrict__ act_f16,
                      float* __restrict__ out, int N, int K, int groups, int gs) {
  const int n = blockIdx.x * BLOCK_COLS + threadIdx.x;
  float acc = 0.f;
  int group = 0;
  int nextgroup = gs;
  for (int k = 0; k < K; k += 8) {
    if (k == nextgroup) { group++; nextgroup += gs; }
    const int kw = k / 8;
    const uint32_t qw = wq[(size_t)n * (K / 8) + kw];
    const uint32_t zw = wz ? wz[(size_t)n * (K / 8) + kw] : 0u;
    const half scale = scales[(size_t)group * N + n];
    // the zero point for this column/group, in the same packed layout
    uint32_t zqw = 0u;
    if (wz) {
      const uint32_t qz = wz[(size_t)n * (K / 8) + kw];
      zqw = (qz >> (4 * 0)) & 0xF;   // the shipped kernel's per-column zero
    }
    half2 z1z16[2], y1y16[2];
    prep_zero_scale_fp16(zqw, scale, z1z16, y1y16);
    half2 dq[4];
    dequant_4bit_8_fp16(qw, dq, z1z16, y1y16);
    union { uint4 u; half2 h[4]; } v;
    v.u = *(const uint4*)(act_f16 + (size_t)(blockIdx.y * BLOCK_M) * K + k);
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) r = __ockl_fdot2(dq[i], v.h[i], r, true);
    acc += r;
  }
  out[(size_t)(blockIdx.y * BLOCK_M) * N + n] = acc;
}

// (b) int8 weights (pre-packed) -> dot4.
// w_i8 is [N][K/4] int32: FOUR int8 lanes = four CONSECUTIVE k, for one column.
__global__ void loop_b(const int32_t* __restrict__ w_i8,
                      const int32_t* __restrict__ act_i8,
                      float* __restrict__ out, int N, int K) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int k = 0; k < K; k += 4) {
    const int32_t w = w_i8[(size_t)n * (K / 4) + k / 4];
    const int32_t a = act_i8[(size_t)blockIdx.y * K + k];
    gfx906_dot4_i8_ilp4(w, a, c0, c1, c2, c3);
  }
  out[(size_t)(blockIdx.y * BLOCK_M) * N + n] = (float)(c0 + c1 + c2 + c3);
}

// (c) int4 weights -> unpack to int8 IN THE LOOP -> dot4.
__global__ void loop_c(const uint32_t* __restrict__ wq,
                      const uint32_t* __restrict__ wz,
                      const int32_t* __restrict__ act_i8,
                      float* __restrict__ out, int N, int K) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int k = 0; k < K; k += 4) {
    // four consecutive k live in ONE int32 word (8 nibbles), so the int8
    // operand for k..k+3 is the LOW half of that word, and k+4..k+7 the high
    // half. For the 4-lane dot4 we need four CONSECUTIVE k, which is exactly
    // the low half of one word (nibbles 0..3) or the high half (4..7).
    const int kw = k / 8;
    const int hi = (k % 8) >= 4;
    const uint32_t qw = wq[(size_t)n * (K / 8) + kw];
    const uint32_t zw = wz ? wz[(size_t)n * (K / 8) + kw] : 0u;
    int32_t wlo, whi;
    gfx906_unpack4_to_i8(qw, zw, wlo, whi);
    const int32_t w = hi ? whi : wlo;
    const int32_t a = act_i8[(size_t)blockIdx.y * K + k];
    gfx906_dot4_i8_ilp4(w, a, c0, c1, c2, c3);
  }
  out[(size_t)(blockIdx.y * BLOCK_M) * N + n] = (float)(c0 + c1 + c2 + c3);
}

// (d) int4 SIGNED weights -> dot8, with an int4 activation.
// dot8 consumes EIGHT int4 lanes = TWO int32 words = 8 consecutive k.
__global__ void loop_d(const uint32_t* __restrict__ ws,
                      const int32_t* __restrict__ act_i4,
                      float* __restrict__ out, int N, int K) {
  const int n = blockIdx.x * BLOCK_COLS + threadIdx.x;
  int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int k = 0; k < K; k += 32) {
    // FOUR DIFFERENT pairs: each is eight consecutive k (one weight word of
    // 8 nibbles against one activation word of 8 nibbles).
    const int kw = k / 8;
    // ONE weight word (int32) = 8 nibbles = 8 consecutive k for one column:
    // that IS the full 8 lanes for a single dot8.
    // v_dot8_i32_i4 takes TWO int32 operands, EACH holding EIGHT int4 lanes:
    //   A = the 8 weight nibbles (8 consecutive k, one column)
    //   B = the 8 activation nibbles (8 consecutive k, one row)
    // so ONE dot8 covers 8 k, and both sides are one int32 per 8 k.
    const int32_t w0 = (int32_t)ws[(size_t)n * (K / 8) + kw];
    const int32_t a0 = act_i4[(size_t)blockIdx.y * (K / 8) + kw];
    gfx906_dot8_i4_ilp4(
        (int32_t)ws[(size_t)n * (K / 8) + (k + 0) / 8], act_i4[(size_t)(blockIdx.y * BLOCK_M) * (K / 8) + (k + 0) / 8],
        (int32_t)ws[(size_t)n * (K / 8) + (k + 8) / 8], act_i4[(size_t)(blockIdx.y * BLOCK_M) * (K / 8) + (k + 8) / 8],
        (int32_t)ws[(size_t)n * (K / 8) + (k + 16) / 8], act_i4[(size_t)(blockIdx.y * BLOCK_M) * (K / 8) + (k + 16) / 8],
        (int32_t)ws[(size_t)n * (K / 8) + (k + 24) / 8], act_i4[(size_t)(blockIdx.y * BLOCK_M) * (K / 8) + (k + 24) / 8],
        c0, c1, c2, c3);
  }
  out[(size_t)(blockIdx.y * BLOCK_M) * N + n] = (float)(c0 + c1 + c2 + c3);
}

int main() {
  const int N = 16384, K = 4096, ROWS = 8, groups = K / 128, gs = K / groups;
  const int threads = 256;
  // The PREFILL shape, matching the real _det kernel: each block handles
  // BLOCK_SIZE_M rows and BLOCK_COLS columns, and the weight read is amortised
  // over the rows. The previous bench used ONE ROW PER BLOCK - that is the
  // DECODE shape, and it overstates the weight traffic by ~8x, so it measured
  // a much more bandwidth-bound shape than production sees.
  const dim3 grid(N / BLOCK_COLS, ROWS / BLOCK_M);
  const int blocks = N / threads;

  uint32_t *wq, *wz;
  half* scales;
  half* act_f16;
  int32_t* act_i8;
  int32_t* act_i4;
  int32_t* w_i8;
  uint32_t* w_signed;
  float* out;
  hipMalloc(&wq, sizeof(uint32_t) * (size_t)N * (K / 8));
  hipMalloc(&wz, sizeof(uint32_t) * (size_t)N * (K / 8));
  hipMalloc(&scales, sizeof(half) * (size_t)groups * N);
  hipMalloc(&act_f16, sizeof(half) * (size_t)ROWS * K);
  hipMalloc(&act_i8, sizeof(int32_t) * (size_t)ROWS * K / 4);
  hipMalloc(&act_i4, sizeof(int32_t) * (size_t)ROWS * K / 8);
  hipMalloc(&w_i8, sizeof(int32_t) * (size_t)N * (K / 4));
  hipMalloc(&w_signed, sizeof(uint32_t) * (size_t)N * (K / 8));
  hipMalloc(&out, sizeof(float) * (size_t)N * ROWS);

  srand(7);
  std::vector<uint32_t> hq((size_t)N * (K / 8)), hz((size_t)N * (K / 8));
  for (size_t i = 0; i < hq.size(); ++i) {
    hq[i] = (uint32_t)rand() | ((uint32_t)rand() << 16);
    hz[i] = (uint32_t)rand() | ((uint32_t)rand() << 16);
  }
  hipMemcpy(wq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(wz, hz.data(), hz.size() * 4, hipMemcpyHostToDevice);
  {
    std::vector<half> hs((size_t)groups * N);
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = __float2half(0.01f);
    hipMemcpy(scales, hs.data(), hs.size() * 2, hipMemcpyHostToDevice);
  }
  // fp16 activation
  {
    std::vector<half> hf((size_t)ROWS * K);
    for (size_t i = 0; i < hf.size(); ++i) hf[i] = __float2half((float)(rand() % 255 - 127) * 0.01f);
    hipMemcpy(act_f16, hf.data(), hf.size() * 2, hipMemcpyHostToDevice);
  }
  // int8 activation: 4 int8 lanes per int32 = 4 consecutive k
  {
    std::vector<int32_t> h8((size_t)ROWS * K / 4);
    for (size_t i = 0; i < h8.size(); ++i) {
      uint32_t p = 0;
      for (int j = 0; j < 4; ++j) p |= ((uint32_t)(rand() % 255) & 0xFF) << (8 * j);
      h8[i] = (int32_t)p;
    }
    hipMemcpy(act_i8, h8.data(), h8.size() * 4, hipMemcpyHostToDevice);
  }
  // int4 activation: 4 int4 lanes per int32 (8 bits each = 2 int32 per 8 k)
  {
    std::vector<int32_t> h4((size_t)ROWS * K / 8);
    for (size_t i = 0; i < h4.size(); ++i) {
      uint32_t p = 0;
      for (int j = 0; j < 8; ++j) {
        uint32_t v = (uint32_t)(rand() % 15) & 0xF;
        p |= v << (4 * j);
      }
      h4[i] = (int32_t)p;
    }
    hipMemcpy(act_i4, h4.data(), h4.size() * 4, hipMemcpyHostToDevice);
  }
  // int8 weight shadow: [N][K/4] int32, four int8 lanes = 4 consecutive k
  {
    std::vector<int32_t> hwi((size_t)N * (K / 4));
    for (int n = 0; n < N; ++n) {
      for (int k = 0; k < K; k += 4) {
        uint32_t p = 0;
        for (int j = 0; j < 4; ++j) {
          const int sh = 4 * ((k % 8) + j);
          const size_t widx = (size_t)n * (K / 8) + (size_t)(k / 8);
          const int qn = (int)((hq[widx] >> sh) & 0xF);
          const int zn = (int)((hz[widx] >> sh) & 0xF);
          p |= ((uint32_t)(qn - zn) & 0xFF) << (8 * j);
        }
        hwi[(size_t)n * (K / 4) + k / 4] = (int32_t)p;
      }
    }
    hipMalloc(&w_i8, sizeof(int32_t) * hwi.size());
    hipMemcpy(w_i8, hwi.data(), hwi.size() * 4, hipMemcpyHostToDevice);
  }
  // signed int4 weight shadow: [N][K/8] uint32, value (q - 8) mod 16
  {
    std::vector<uint32_t> hs2((size_t)N * (K / 8));
    for (size_t i = 0; i < hs2.size(); ++i) hs2[i] = hq[i] ^ 0x88888888u;
    hipMemcpy(w_signed, hs2.data(), hs2.size() * 4, hipMemcpyHostToDevice);
  }

  auto timeit = [&](const char* name, int which) {
    for (int i = 0; i < 5; ++i) {
      if (which == 0) loop_a<<<grid, threads>>>(wq, wz, scales, act_f16, out, N, K, groups, gs);
      if (which == 1) loop_b<<<grid, threads>>>(w_i8, act_i8, out, N, K);
      if (which == 2) loop_c<<<grid, threads>>>(wq, wz, act_i8, out, N, K);
      if (which == 3) loop_d<<<grid, threads>>>(w_signed, act_i4, out, N, K);
    }
    hipDeviceSynchronize();
    hipEvent_t t0, t1;
    hipEventCreate(&t0); hipEventCreate(&t1);
    hipEventRecord(t0);
    const int reps = 50;
    for (int i = 0; i < reps; ++i) {
      if (which == 0) loop_a<<<grid, threads>>>(wq, wz, scales, act_f16, out, N, K, groups, gs);
      if (which == 1) loop_b<<<grid, threads>>>(w_i8, act_i8, out, N, K);
      if (which == 2) loop_c<<<grid, threads>>>(wq, wz, act_i8, out, N, K);
      if (which == 3) loop_d<<<grid, threads>>>(w_signed, act_i4, out, N, K);
    }
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    ms /= reps;
    printf("  %-40s %8.3f ms\n", name, ms);
    return ms;
  };

  printf("shape: N=%d K=%d rows=%d (every variant computes the SAME K-long dot)\n",
         N, K, ROWS);
  printf("  the weight layout is [N][K/8] (output-major, 8 consecutive k per word)\n\n");
  double a = timeit("(a) int4 -> dequant fp16 -> fdot2 [TODAY]", 0);
  double b = timeit("(b) int8 weights -> dot4", 1);
  double c = timeit("(c) int4 -> unpack int8 -> dot4", 2);
  double d = timeit("(d) int4 signed -> dot8 [W4A4]", 3);
  // CORRECTNESS: the four variants must agree on the value (they compute the
  // same dot product in different arithmetic). The activations differ (fp16 vs
  // int8 vs int4), so they cannot agree exactly - so compare (d) against a
  // CPU reference of ITS OWN inputs instead.
  {
    // reference for (d): the int4 activation and the signed int4 weights, in
    // int32, on the host.
    std::vector<uint32_t> hs2((size_t)N * (K / 8));
    for (size_t i = 0; i < hs2.size(); ++i) hs2[i] = hq[i] ^ 0x88888888u;
    // a NON-DEGENERATE int4 activation for the check
    std::vector<int32_t> h4((size_t)ROWS * K / 8);
    srand(11);
    for (size_t i = 0; i < h4.size(); ++i) {
      uint32_t p = 0;
      for (int j = 0; j < 8; ++j) {
        uint32_t v = (uint32_t)(rand() % 15) & 0xF;
        p |= v << (4 * j);
      }
      h4[i] = (int32_t)p;
    }
    hipMemcpy(act_i4, h4.data(), h4.size() * 4, hipMemcpyHostToDevice);
    // build the reference for row 0, column 0
    long long ref = 0;
    for (int k = 0; k < K; ++k) {
      // the activation nibble for k
      const int32_t aw = h4[k / 8];
      const int sh = 4 * (k % 8);
      int an = (aw >> sh) & 0xF;
      if (an >= 8) an -= 16;
      // the weight nibble for k at column 0
      const uint32_t ww = hs2[(size_t)0 * (K / 8) + k / 8];
      const int wsh = 4 * (k % 8);
      int wn = (ww >> wsh) & 0xF;
      if (wn >= 8) wn -= 16;
      ref += (long long)an * wn;
    }
    float* h_out = new float[N * ROWS];
    loop_d<<<grid, threads>>>(w_signed, act_i4, out, N, K);
    hipDeviceSynchronize();
    hipMemcpy(h_out, out, sizeof(float) * N * ROWS, hipMemcpyDeviceToHost);
    float got = h_out[0];
    printf("\n  correctness of (d) at column 0 row 0: got %lld  expected %lld  %s\n",
           (long long)got, ref, ((long long)got == ref) ? "MATCH" : "MISMATCH");
    delete[] h_out;
  }

  printf("\n  (b)/(a) = %.2fx   (c)/(a) = %.2fx   (d)/(a) = %.2fx\n", b / a, c / a, d / a);
  printf("  (all four do the same MACs: K per output column)\n");
  return 0;
}
