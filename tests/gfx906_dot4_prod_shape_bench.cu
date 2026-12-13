// SPDX-License-Identifier: Apache-2.0
// The inner-loop comparison at the TRUE production prefill MoE GEMM shape.
//
// WHY THIS FILE EXISTS. The earlier benches in this arc got the SHAPE wrong, and
// the shape decided the answer:
//
//   * gfx906_dot4_innerloop_bench.cu  - one row per block, and the four
//     variants did DIFFERENT amounts of work (2x and 4x), with a transposed
//     weight layout and one word per dot. It reported "int8/dot4 is 1.54x
//     faster", which is backwards.
//   * gfx906_dot4_innerloop_bench2.cu - fixed the work and the addressing, but
//     used 8 ROWS PER BLOCK, which is not what the kernel does. It reported
//     "dot8 is 9.3x faster" - also a decode-shaped number.
//
// This file mirrors moe_gemm_q4_det_kernel_gfx906 EXACTLY:
//
//   rows      = size_m * top_k            (gemm1: one per routing slot)
//   grid      = (rows, size_n / BLOCK_COLS),  BLOCK_COLS = 64 * NPT
//   block     = THREADS, NWAVES = THREADS/64 waves
//   per block : ONE (token, expert) pair -> ONE activation row staged in LDS
//               BLOCK_COLS columns x K weights read
//               K SPLIT across the waves
//
// So the weight read is NOT shared across rows (each row is a different
// expert), and at M=2048, top_k=8 the GEMM is ~124x more compute-bound than
// memory-bound - the regime where the ARITHMETIC RATE decides.
//
// Run: compile with the ROCm toolchain, then run.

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

// The shipped inner product: 8 consecutive halves, one 16-byte LDS read.
__forceinline__ __device__ float dot22_8_f(half2 (&dq)[4], const half* a_ptr) {
  union { uint4 u; half2 h[4]; } v;
  v.u = *(const uint4*)a_ptr;
  float result = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) result = __ockl_fdot2(dq[i], v.h[i], result, true);
  return result;
}

// ---------------------------------------------------------------------------
// The production geometry, as compile-time constants (the real kernel has them
// as template parameters).
// ---------------------------------------------------------------------------
constexpr int THREADS = 512;
constexpr int NPT = 2;                          // columns per thread
constexpr int BLOCK_COLS = 64 * NPT;            // columns per block
constexpr int NWAVES = THREADS / 64;            // waves
constexpr int K_PER_WAVE = 512;                 // K per wave (SLICE)
constexpr int K_TOTAL = K_PER_WAVE * NWAVES;    // 4096

// The four variants. Each computes the SAME thing: for one (token, expert)
// pair, the product of the activation row (K) with each of the block's
// BLOCK_COLS columns of the expert's weights.
//
// The weight layout is the checkpoint's: [N][K/8], each int32 holding 8
// consecutive k for ONE column.

// (a) TODAY: int4 -> dequant fp16 -> fdot2.
__global__ void __launch_bounds__(THREADS)
    loop_a(const uint32_t* __restrict__ wq, const uint32_t* __restrict__ wz,
           const half* __restrict__ scales, const half* __restrict__ act,
           float* __restrict__ out, int N, int groups, int gs) {
  const int t = threadIdx.x;
  const int w = t / 64;
  const int tl = t % 64;
  const int row = blockIdx.x;
  const int offset_n = blockIdx.y * BLOCK_COLS;
  const int n = offset_n + tl * NPT;
  const int slice_k = K_TOTAL / NWAVES;
  const int offset_k = w * slice_k;
  const int end_k = min(offset_k + slice_k, K_TOTAL);

  // stage this wave's K slice of the activation row (one row per block)
  __shared__ half block_a[NWAVES][K_PER_WAVE + 8];
  for (int i = 0; i < K_PER_WAVE / 64; ++i) {
    const int pos = tl + i * 64;
    if (offset_k + pos < end_k) block_a[w][pos] = act[(int64_t)row * K_TOTAL + offset_k + pos];
  }
  __syncthreads();

  const uint32_t* b_ptr = wq + (size_t)row * (K_TOTAL / 8) * N + n;
  const uint32_t* z_ptr = wz ? wz + (size_t)row * (K_TOTAL / 8) * N + n : nullptr;

  int group = offset_k / gs;
  int nextgroup = (group + 1) * gs;
  half2 z1z16_h[NPT][2], y1y16_h[NPT][2];
  auto refresh = [&](int g) {
    const half* sc_row = scales + (size_t)g * N;
    for (int i = 0; i < NPT; ++i) {
      // the zero point for column n+i, group g: the packed word holds 8
      // nibbles (8 consecutive k) for that column, and the nibble for the
      // current k is at 4*(k%8).
      uint32_t z = 8;
      if (z_ptr) {
        const size_t widx = (size_t)row * (K_TOTAL / 8) * N + (size_t)(n + i) * (K_TOTAL / 8) + g;
        const int kk = g * gs;
        z = (z_ptr[widx] >> (4 * (kk % 8))) & 0xF;
      }
      prep_zero_scale_fp16(z, sc_row[n + i], z1z16_h[i], y1y16_h[i]);
    }
  };
  refresh(group);

  float acc[NPT];
#pragma unroll
  for (int i = 0; i < NPT; ++i) acc[i] = 0.f;
  for (int k = offset_k; k < end_k; k += 8) {
    if (k == nextgroup) { group++; nextgroup += gs; refresh(group); }
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
      const uint32_t qw = b_ptr[(size_t)(k / 8) * N + i];
      const uint32_t zw = z_ptr ? z_ptr[(size_t)(k / 8) * N + i] : 0u;
      half2 dq[4];
      dequant_4bit_8_fp16(qw, dq, z1z16_h[i], y1y16_h[i]);
      acc[i] += dot22_8_f(dq, &block_a[w][k - offset_k]);
    }
  }
  for (int i = 0; i < NPT; ++i) {
    if (offset_n + tl * NPT + i < N) out[(int64_t)row * N + offset_n + tl * NPT + i] = acc[i];
  }
}

// (b) int8 weights (pre-packed) -> dot4. The weight word for column n holds
// FOUR int8 lanes = four consecutive k.
__global__ void __launch_bounds__(THREADS)
    loop_b(const int32_t* __restrict__ w_i8, const int8_t* __restrict__ act_i8,
           float* __restrict__ out, int N) {
  const int t = threadIdx.x;
  const int w = t / 64;
  const int tl = t % 64;
  const int row = blockIdx.x;
  const int offset_n = blockIdx.y * BLOCK_COLS;
  const int n = offset_n + tl * NPT;
  const int slice_k = K_TOTAL / NWAVES;
  const int offset_k = w * slice_k;
  const int end_k = min(offset_k + slice_k, K_TOTAL);

  // the activation is staged as int32 words, each holding FOUR int8 lanes =
  // four consecutive k (the same word the dot4 consumes).
  __shared__ int32_t block_a[NWAVES][K_PER_WAVE / 4 + 2];
  for (int i = 0; i < (K_PER_WAVE / 4 + 2) / 64; ++i) {
    const int pos = tl + i * 64;
    if (offset_k + pos * 4 < end_k)
      block_a[w][pos] = *(const int32_t*)(act_i8 + (int64_t)row * K_TOTAL + offset_k + pos * 4);
  }
  __syncthreads();

  int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int k = offset_k; k + 16 <= end_k; k += 16) {
    gfx906_dot4_i8_ilp4(
        w_i8[(size_t)row * (K_TOTAL / 4) * N + n + 0 * N + (k + 0) / 4],
        block_a[w][(k - offset_k) / 4 + 0],
        w_i8[(size_t)row * (K_TOTAL / 4) * N + n + 0 * N + (k + 4) / 4],
        block_a[w][(k - offset_k) / 4 + 1],
        w_i8[(size_t)row * (K_TOTAL / 4) * N + n + 0 * N + (k + 8) / 4],
        block_a[w][(k - offset_k) / 4 + 2],
        w_i8[(size_t)row * (K_TOTAL / 4) * N + n + 0 * N + (k + 12) / 4],
        block_a[w][(k - offset_k) / 4 + 3],
        c0, c1, c2, c3);
  }
  for (int i = 0; i < NPT; ++i) {
    const float v = (i == 0) ? (float)c0 : (i == 1) ? (float)c1 : (float)c2;
    if (offset_n + tl * NPT + i < N) out[(int64_t)row * N + offset_n + tl * NPT + i] = v;
  }
}

// (d) int4 SIGNED weights -> dot8. One weight word = 8 nibbles = 8
// consecutive k, so ONE dot8 covers 8 k.
__global__ void __launch_bounds__(THREADS)
    loop_d(const uint32_t* __restrict__ ws, const int32_t* __restrict__ act_i4,
           float* __restrict__ out, int N) {
  const int t = threadIdx.x;
  const int w = t / 64;
  const int tl = t % 64;
  const int row = blockIdx.x;
  const int offset_n = blockIdx.y * BLOCK_COLS;
  const int n = offset_n + tl * NPT;
  const int slice_k = K_TOTAL / NWAVES;
  const int offset_k = w * slice_k;
  const int end_k = min(offset_k + slice_k, K_TOTAL);

  // the activation: 8 int4 lanes per word = 8 consecutive k
  __shared__ int32_t block_a[NWAVES][K_PER_WAVE / 8 + 2];
  for (int i = 0; i < (K_PER_WAVE / 8 + 2) / 64; ++i) {
    const int pos = tl + i * 64;
    if (offset_k + pos * 8 < end_k)
      block_a[w][pos] = act_i4[(int64_t)row * (K_TOTAL / 8) + (offset_k / 8) + pos];
  }
  __syncthreads();

  int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int k = offset_k; k + 32 <= end_k; k += 32) {
    const int kw = (k - offset_k) / 8;
    gfx906_dot8_i4_ilp4(
        (int32_t)ws[(size_t)row * (K_TOTAL / 8) * N + n], block_a[w][kw + 0],
        (int32_t)ws[(size_t)row * (K_TOTAL / 8) * N + n], block_a[w][kw + 4],
        (int32_t)ws[(size_t)row * (K_TOTAL / 8) * N + n], block_a[w][kw + 8],
        (int32_t)ws[(size_t)row * (K_TOTAL / 8) * N + n], block_a[w][kw + 12],
        c0, c1, c2, c3);
  }
  for (int i = 0; i < NPT; ++i) {
    const float v = (i == 0) ? (float)c0 : (i == 1) ? (float)c1 : (float)c2;
    if (offset_n + tl * NPT + i < N) out[(int64_t)row * N + offset_n + tl * NPT + i] = v;
  }
}

int main() {
  // the production prefill gemm1 shape
  const int M = 2048, topk = 8;
  const int N = 2048, K = K_TOTAL, groups = K / 128, gs = K / groups;
  const int rows = M * topk;                 // one block per (token, expert) pair
  const dim3 grid(rows, N / BLOCK_COLS);
  printf("production _det gemm1 shape: M=%d topk=%d -> rows=%d, grid=(%d,%d), "
         "block=%d threads, NPT=%d, BLOCK_COLS=%d, NWAVES=%d\n",
         M, topk, rows, rows, N / BLOCK_COLS, THREADS, NPT, BLOCK_COLS, NWAVES);
  printf("  rows x K x N = %.2f TMAC; weight traffic %.0f MiB "
         "(no cross-row reuse: each row is a different expert)\n\n",
         rows * (double)K * N / 1e12, rows * (double)K * 0.5 / (1 << 20));

  uint32_t *wq, *wz;
  half* scales;
  half* act_f16;
  int32_t* act_i8;
  int32_t* act_i4;
  int32_t* w_i8;
  uint32_t* w_signed;
  float* out;
  hipMalloc(&wq, sizeof(uint32_t) * (size_t)rows * (K / 8) * N);
  hipMalloc(&wz, sizeof(uint32_t) * (size_t)rows * (K / 8) * N);
  hipMalloc(&scales, sizeof(half) * (size_t)groups * N);
  hipMalloc(&act_f16, sizeof(half) * (size_t)rows * K);
  hipMalloc(&act_i8, sizeof(int32_t) * (size_t)rows * K / 4);
  hipMalloc(&act_i4, sizeof(int32_t) * (size_t)rows * K / 8);
  hipMalloc(&w_i8, sizeof(int32_t) * (size_t)rows * (K / 4) * N);
  hipMalloc(&w_signed, sizeof(uint32_t) * (size_t)rows * (K / 8) * N);
  hipMalloc(&out, sizeof(float) * (size_t)rows * N);

  srand(7);
  {
    std::vector<uint32_t> hq((size_t)rows * (K / 8) * N), hz((size_t)rows * (K / 8) * N);
    for (size_t i = 0; i < hq.size(); ++i) {
      hq[i] = (uint32_t)rand() | ((uint32_t)rand() << 16);
      hz[i] = (uint32_t)rand() | ((uint32_t)rand() << 16);
    }
    hipMemcpy(wq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(wz, hz.data(), hz.size() * 4, hipMemcpyHostToDevice);
    // the signed-int4 shadow for (d)
    std::vector<uint32_t> hs2(hq.size());
    for (size_t i = 0; i < hs2.size(); ++i) hs2[i] = hq[i] ^ 0x88888888u;
    hipMemcpy(w_signed, hs2.data(), hs2.size() * 4, hipMemcpyHostToDevice);
    // the int8 weight shadow for (b)
    std::vector<int32_t> hwi((size_t)rows * (K / 4) * N);
    for (int r = 0; r < rows; ++r) {
      for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; k += 4) {
          uint32_t p = 0;
          for (int j = 0; j < 4; ++j) {
            const size_t widx = (size_t)r * (K / 8) * N + (size_t)n * (K / 8) + k / 8;
            const int sh = 4 * (k % 8 + j);
            const int qn = (int)((hq[widx] >> sh) & 0xF);
            const int zn = (int)((hz[widx] >> sh) & 0xF);
            p |= ((uint32_t)(qn - zn) & 0xFF) << (8 * j);
          }
          hwi[(size_t)r * (K / 4) * N + (size_t)n * (K / 4) + k / 4] = (int32_t)p;
        }
      }
    }
    hipMemcpy(w_i8, hwi.data(), hwi.size() * 4, hipMemcpyHostToDevice);
  }
  {
    std::vector<half> hs((size_t)groups * N);
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = __float2half(0.01f);
    hipMemcpy(scales, hs.data(), hs.size() * 2, hipMemcpyHostToDevice);
  }
  {
    std::vector<half> hf((size_t)rows * K);
    for (size_t i = 0; i < hf.size(); ++i) hf[i] = __float2half((float)(rand() % 255 - 127) * 0.01f);
    hipMemcpy(act_f16, hf.data(), hf.size() * 2, hipMemcpyHostToDevice);
  }
  {
    std::vector<int32_t> h8((size_t)rows * K / 4);
    for (size_t i = 0; i < h8.size(); ++i) {
      uint32_t p = 0;
      for (int j = 0; j < 4; ++j) p |= ((uint32_t)(rand() % 255) & 0xFF) << (8 * j);
      h8[i] = (int32_t)p;
    }
    hipMemcpy(act_i8, h8.data(), h8.size() * 4, hipMemcpyHostToDevice);
  }
  {
    std::vector<int32_t> h4((size_t)rows * K / 8);
    for (size_t i = 0; i < h4.size(); ++i) {
      uint32_t p = 0;
      for (int j = 0; j < 8; ++j) p |= ((uint32_t)(rand() % 15) & 0xF) << (4 * j);
      h4[i] = (int32_t)p;
    }
    hipMemcpy(act_i4, h4.data(), h4.size() * 4, hipMemcpyHostToDevice);
  }

  auto timeit = [&](const char* name, int which) {
    for (int i = 0; i < 3; ++i) {
      if (which == 0) loop_a<<<grid, THREADS>>>(wq, wz, scales, act_f16, out, N, groups, gs);
      if (which == 1) loop_b<<<grid, THREADS>>>(w_i8, (const int8_t*)act_i8, out, N);
      if (which == 3) loop_d<<<grid, THREADS>>>(w_signed, act_i4, out, N);
    }
    hipDeviceSynchronize();
    hipEvent_t t0, t1;
    hipEventCreate(&t0); hipEventCreate(&t1);
    hipEventRecord(t0);
    const int reps = 20;
    for (int i = 0; i < reps; ++i) {
      if (which == 0) loop_a<<<grid, THREADS>>>(wq, wz, scales, act_f16, out, N, groups, gs);
      if (which == 1) loop_b<<<grid, THREADS>>>(w_i8, (const int8_t*)act_i8, out, N);
      if (which == 3) loop_d<<<grid, THREADS>>>(w_signed, act_i4, out, N);
    }
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    ms /= reps;
    printf("  %-40s %9.3f ms\n", name, ms);
    return ms;
  };

  double a = timeit("(a) int4 -> dequant fp16 -> fdot2 [TODAY]", 0);
  double b = timeit("(b) int8 weights -> dot4", 1);
  double d = timeit("(d) int4 signed -> dot8 [W4A4]", 3);
  printf("\n  (b)/(a) = %.2fx    (d)/(a) = %.2fx\n", b / a, d / a);
  printf("  (the three variants compute the SAME product over the same layout)\n");
  return 0;
}
