// SPDX-License-Identifier: Apache-2.0
// Standalone benchmark of the three candidate inner loops for the W4A8 prefill
// MoE GEMM, at the real shape.
//
//   (a) TODAY: int4 weights -> dequant to fp16 -> fdot2
//   (b) CEILING: int8 weights (precomputed at load time) -> dot4
//   (c) REALISTIC: int4 weights -> unpack to int8 in the loop -> dot4
//
// (b) is not free: it needs the weights repacked to int8 at load time (2x the
// weight VRAM), and it reads 2x the weight bytes per step. (c) needs no
// repacking but pays an unpack in the inner loop.
//
// The measured difference between (a), (b) and (c) is what decides whether the
// W4A8 lever is worth building, so this is the gate that comes BEFORE the
// kernel.
//
// Run:  .venv/bin/python tests/gfx906_dot4_innerloop_bench.py

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "/home/user/vllm-gfx906-mobydick/csrc/rocm/gfx906_dot4.h"

// v_dot8_i32_i4: two packed i32 operands, each holding EIGHT signed 4-bit
// values, accumulating into int32. Verified on an MI50: same-lane, signed.
__device__ __forceinline__ int32_t gfx906_dot8_i4(int32_t a, int32_t b,
                                                  int32_t acc) {
  int32_t r;
  asm volatile("v_dot8_i32_i4 %0, %1, %2, %3"
               : "=v"(r) : "v"(a), "v"(b), "v"(0));
  return r + acc;
}

// FOUR independent dot8 accumulators (the ILP requirement).
__device__ __forceinline__ void gfx906_dot8_i4_ilp4(
    int32_t wa, int32_t wb, int32_t& acc0, int32_t& acc1,
    int32_t& acc2, int32_t& acc3) {
  int32_t r0, r1, r2, r3;
  asm volatile("v_dot8_i32_i4 %0, %1, %2, %3" : "=v"(r0) : "v"(wa), "v"(wb), "v"(0));
  asm volatile("v_dot8_i32_i4 %0, %1, %2, %3" : "=v"(r1) : "v"(wa), "v"(wb), "v"(0));
  asm volatile("v_dot8_i32_i4 %0, %1, %2, %3" : "=v"(r2) : "v"(wa), "v"(wb), "v"(0));
  asm volatile("v_dot8_i32_i4 %0, %1, %2, %3" : "=v"(r3) : "v"(wa), "v"(wb), "v"(0));
  acc0 += r0; acc1 += r1; acc2 += r2; acc3 += r3;
}

// ---- the fp16 path's helpers, copied from moe_q_gemm_gfx906.cu so the
// comparison is against the real thing ----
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
  float result = 0.f;
  // the union form is what the shipped kernel uses: one 16-byte LDS read for
  // 8 halves, and it is what __ockl_fdot2's __2f16 argument expects.
  union {
    uint4 u;
    half2 h[4];
  } v;
  v.u = *(const uint4*)a_ptr;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    result = __ockl_fdot2(dq[i], v.h[i], result, true);
  }
  return result;
}

// The int4 -> int8 conversion the REALISTIC path needs: one packed int32 (8
// nibbles) -> two int32 dot4 words (four int8 lanes each).
__device__ __forceinline__ void unpack8_nibbles_to_i8(
    uint32_t qw, uint32_t zw, int32_t& lo, int32_t& hi) {
  auto lane = [](uint32_t q, uint32_t z, int sh) -> int32_t {
    int qn = (int)((q >> sh) & 0xF);
    int zn = (int)((z >> sh) & 0xF);
    return (int32_t)(qn - zn);
  };
  lo = gfx906_pack4_i8(lane(qw, zw, 0), lane(qw, zw, 4), lane(qw, zw, 8),
                        lane(qw, zw, 12));
  hi = gfx906_pack4_i8(lane(qw, zw, 16), lane(qw, zw, 20), lane(qw, zw, 24),
                        lane(qw, zw, 28));
}

// (a) today's inner loop: dequant to fp16, fdot2.
__global__ void loop_fp16(const uint32_t* __restrict__ wq,
                          const uint32_t* __restrict__ wz,
                          const half* __restrict__ scales,
                          const int8_t* __restrict__ act_i8,
                          const half* __restrict__ act_f16,
                          float* __restrict__ out, int N, int K, int groups,
                          int row) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int gs = K / groups;
  float acc = 0.f;
  for (int k = 0; k < K; k += 8) {
    uint32_t qw = wq[(size_t)(k / 8) * N + n];
    uint32_t zw = wz ? wz[(size_t)(k / 8) * N + n] : 0u;
    int g = k / gs;
    half2 z1z16[2], y1z16[2];
    prep_zero_scale_fp16(zw ? ((zw >> (0)) & 0xF) : 8u, scales[(size_t)g * N + n],
                          z1z16, y1z16);
    half2 dq[4];
    dequant_4bit_8_fp16(qw, dq, z1z16, y1z16);
    acc += dot22_8_f(dq, act_f16 + (size_t)row * K + k);
  }
  out[n] = acc;
}

// (b) the CEILING: weights already int8, activation int8, dot4.
__global__ void loop_i8_ceiling(const int8_t* __restrict__ w_i8,
                                const int8_t* __restrict__ act_i8,
                                float* __restrict__ out, int N, int K, int row) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
  for (int k = 0; k < K; k += 32) {
    for (int j = 0; j < 4; ++j) {
      const int32_t* wp = (const int32_t*)(w_i8 + (size_t)(k + 4 * j) * N + n);
      const int32_t* ap = (const int32_t*)(act_i8 + (size_t)row * K + k + 4 * j);
      gfx906_dot4_i8_ilp4(wp[0], ap[0], acc0, acc1, acc2, acc3);
    }
  }
  out[n] = (float)(acc0 + acc1 + acc2 + acc3);
}

// (c) the REALISTIC path: int4 weights unpacked to int8 in the loop, dot4.
__global__ void loop_i8_unpack(const uint32_t* __restrict__ wq,
                              const uint32_t* __restrict__ wz,
                              const int8_t* __restrict__ act_i8,
                              float* __restrict__ out, int N, int K, int row) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
  for (int k = 0; k < K; k += 32) {
    for (int j = 0; j < 4; ++j) {
      const size_t widx = (size_t)(k + 8 * j) / 8;
      uint32_t qw = wq[(size_t)widx * N + n];
      uint32_t zw = wz ? wz[(size_t)widx * N + n] : 0u;
      int32_t wlo, whi;
      unpack8_nibbles_to_i8(qw, zw, wlo, whi);
      const int32_t* ap = (const int32_t*)(act_i8 + (size_t)row * K + k + 8 * j);
      gfx906_dot4_i8_ilp4(wlo, ap[0], acc0, acc1, acc2, acc3);
      gfx906_dot4_i8_ilp4(whi, ap[1], acc0, acc1, acc2, acc3);
    }
  }
  out[n] = (float)(acc0 + acc1 + acc2 + acc3);
}

// (d) the W4A4 route: signed int4 weights consumed DIRECTLY by dot8 (no
// unpack, no zero subtraction) with an int4 activation. Same 4 bits/weight, so
// NO extra VRAM. The activation is packed as four int4 per int32.
__global__ void loop_i4_dot8(const uint32_t* __restrict__ w_signed,
                              const int32_t* __restrict__ act_i4,
                              float* __restrict__ out, int N, int K, int row) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
  for (int k = 0; k < K; k += 32) {
    for (int j = 0; j < 4; ++j) {
      const size_t widx = (size_t)(k + 8 * j) / 8;
      const int32_t* wp = (const int32_t*)(w_signed + widx * N + n);
      const int32_t* ap = (const int32_t*)(act_i4 + (size_t)row * K / 8 + k / 8 + j);
      gfx906_dot8_i4_ilp4(wp[0], ap[0], acc0, acc1, acc2, acc3);
    }
  }
  out[n] = (float)(acc0 + acc1 + acc2 + acc3);
}

int main(int argc, char** argv) {
  // The MI50 has a 4 MiB L2. With N=2048 the int4 weights are 4 MiB and fit
  // IN L2, so the measurement was L2 bandwidth, not HBM. The real prefill MoE
  // weight set is far larger than L2, so sweep N to get past it.
  const int N = 16384, K = 4096, ROWS = 8, groups = K / 128;
  const int threads = 256;
  const int blocks = N / threads;

  uint32_t *wq, *wz;
  half* scales;
  int8_t* act_i8;
  half* act_f16;
  float* out;
  hipMalloc(&wq, sizeof(uint32_t) * (size_t)(K / 8) * N);
  hipMalloc(&wz, sizeof(uint32_t) * (size_t)(K / 8) * N);
  hipMalloc(&scales, sizeof(half) * (size_t)groups * N);
  hipMalloc(&act_i8, (size_t)ROWS * K);
  hipMalloc(&act_f16, sizeof(half) * (size_t)ROWS * K);
  hipMalloc(&out, sizeof(float) * N);

  printf("phase 1: allocated device buffers\n"); fflush(stdout);
  std::vector<uint32_t> hq((size_t)(K / 8) * N), hz((size_t)(K / 8) * N);
  std::vector<half> hs((size_t)groups * N);
  std::vector<int8_t> ha((size_t)ROWS * K);
  std::vector<half> haf((size_t)ROWS * K);
  srand(7);
  for (size_t i = 0; i < hq.size(); ++i) {
    hq[i] = (uint32_t)rand() | ((uint32_t)rand() << 16);
    hz[i] = (uint32_t)rand() | ((uint32_t)rand() << 16);
  }
  printf("  2a: q/z filled\n"); fflush(stdout);
  for (size_t i = 0; i < hs.size(); ++i) hs[i] = __float2half(0.01f);
  printf("  2b: scales filled\n"); fflush(stdout);
  for (size_t i = 0; i < ha.size(); ++i) {
    int v = (int)(rand() % 255) - 127;
    ha[i] = (int8_t)v;
    haf[i] = __float2half((float)v * 0.01f);
  }
  printf("  2c: act filled\n"); fflush(stdout);
  hipMemcpy(wq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(wz, hz.data(), hz.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(scales, hs.data(), hs.size() * 2, hipMemcpyHostToDevice);
  hipMemcpy(act_i8, ha.data(), ha.size(), hipMemcpyHostToDevice);
  hipMemcpy(act_f16, haf.data(), haf.size() * 2, hipMemcpyHostToDevice);

  // the int8 shadow weights for the CEILING path: (q - zero) as int8, in the
  // 4-per-int32 layout dot4 wants.
  std::vector<int8_t> hw((size_t)K * N);
  // (the benchmark only needs the access pattern, not distinct values)
  // hw is laid out as [k][n] int8 (k-major), which is what the CEILING kernel
  // reads: element (k, n) is at k*N + n.
  // hq/hz are [word][n] uint32, and word w holds the 8 weights of k = w*8..w*8+7
  // for column n.
  // hq/hz are [ (K/8) ][ N ] uint32: word (k/8, n) holds the 8 weights of
  // k = k0..k0+7 for column n, where k0 = 8 * (k/8).
  for (int k0 = 0; k0 < K; k0 += 8) {
    for (int n = 0; n < N; ++n) {
      const size_t w = (size_t)(k0 / 8) * N + n;
      for (int i = 0; i < 8; ++i) {
        int qn = (int)((hq[w] >> (4 * i)) & 0xF);
        int zn = (int)((hz[w] >> (4 * i)) & 0xF);
        hw[(size_t)(k0 + i) * N + n] = (int8_t)(qn - zn);
      }
    }
  }
  printf("phase 2: host weight shadow built (%zu MiB)\n", hw.size()/1048576); fflush(stdout);
  int8_t* hw_dev;
  hipMalloc(&hw_dev, hw.size());
  hipMemcpy(hw_dev, hw.data(), hw.size(), hipMemcpyHostToDevice);

  printf("phase 3: running the loops\n"); fflush(stdout);
  auto timeit = [&](const char* name, void (*kern)(const uint32_t*,
                                                  const uint32_t*, const half*,
                                                  const int8_t*, const half*,
                                                  float*, int, int, int, int),
                     const uint32_t* a, const uint32_t* b, const half* c,
                     const int8_t* d, const half* e, float* f) {
    for (int i = 0; i < 5; ++i) kern<<<blocks, threads>>>(a, b, c, d, e, f, N, K, groups, 0);
    hipDeviceSynchronize();
    hipEvent_t t0, t1;
    hipEventCreate(&t0); hipEventCreate(&t1);
    hipEventRecord(t0);
    const int reps = 50;
    for (int i = 0; i < reps; ++i) kern<<<blocks, threads>>>(a, b, c, d, e, f, N, K, groups, 0);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    ms /= reps;
    // bytes of weight traffic per call (the dominant term at low M)
    double wbytes = (double)K * N * (name[0] == 'i' ? 1.0 : 0.5);
    printf("  %-28s %8.3f ms   weight traffic %6.2f MiB  -> %6.1f GB/s\n",
           name, ms, wbytes / 1024.0 / 1024.0,
           (wbytes / (1024.0 * 1024.0)) / (ms / 1000.0));
    return ms;
  };

  printf("shape: N=%d K=%d rows=%d (one row per call; the real kernel does %d)\n",
         N, K, ROWS, ROWS);
  double a = 0;
  {
    hipEvent_t t0, t1; hipEventCreate(&t0); hipEventCreate(&t1);
    for (int i = 0; i < 5; ++i)
      loop_fp16<<<blocks, threads>>>(wq, wz, scales, act_i8, act_f16, out, N, K, groups, 0);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int i = 0; i < 50; ++i)
      loop_fp16<<<blocks, threads>>>(wq, wz, scales, act_i8, act_f16, out, N, K, groups, 0);
    hipEventRecord(t1); hipEventSynchronize(t1);
    float ms; hipEventElapsedTime(&ms, t0, t1); ms /= 50;
    a = ms;
    printf("  %-28s %8.3f ms   weight traffic %6.2f MiB  -> %6.1f GB/s\n",
           "(a) int4 -> dequant fp16 -> fdot2", ms,
           (double)K * N * 0.5 / 1048576.0,
           ((double)K * N * 0.5 / 1048576.0) / (ms / 1000.0));
  }
  double b = 0;
  {
    hipEvent_t t0, t1; hipEventCreate(&t0); hipEventCreate(&t1);
    for (int i = 0; i < 5; ++i)
      loop_i8_ceiling<<<blocks, threads>>>(hw_dev, act_i8, out, N, K, 0);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int i = 0; i < 50; ++i)
      loop_i8_ceiling<<<blocks, threads>>>(hw_dev, act_i8, out, N, K, 0);
    hipEventRecord(t1); hipEventSynchronize(t1);
    float ms; hipEventElapsedTime(&ms, t0, t1); ms /= 50;
    b = ms;
    printf("  %-28s %8.3f ms   weight traffic %6.2f MiB  -> %6.1f GB/s\n",
           "(b) int8 weights -> dot4", ms,
           (double)K * N * 1.0 / 1048576.0,
           ((double)K * N * 1.0 / 1048576.0) / (ms / 1000.0));
  }
  double c = 0;
  {
    hipEvent_t t0, t1; hipEventCreate(&t0); hipEventCreate(&t1);
    for (int i = 0; i < 5; ++i)
      loop_i8_unpack<<<blocks, threads>>>(wq, wz, act_i8, out, N, K, 0);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int i = 0; i < 50; ++i)
      loop_i8_unpack<<<blocks, threads>>>(wq, wz, act_i8, out, N, K, 0);
    hipEventRecord(t1); hipEventSynchronize(t1);
    float ms; hipEventElapsedTime(&ms, t0, t1); ms /= 50;
    c = ms;
    printf("  %-28s %8.3f ms   weight traffic %6.2f MiB  -> %6.1f GB/s\n",
           "(c) int4 -> unpack int8 -> dot4", ms,
           (double)K * N * 0.5 / 1048576.0,
           ((double)K * N * 0.5 / 1048576.0) / (ms / 1000.0));
  }
  // (d) W4A4: signed int4 weights (the checkpoint is SYMMETRIC, so the
  // dequantised value (q - 8) IS a signed 4-bit value) consumed directly by
  // dot8, with an int4 activation. Same 4 bits/weight: NO extra VRAM.
  {
    // signed weight shadow: same packed layout, values as (q - 8) mod 16
    std::vector<uint32_t> hsigned((size_t)(K / 8) * N);
    for (size_t i = 0; i < hsigned.size(); ++i) {
      hsigned[i] = hq[i] ^ 0x88888888u;   // (q - 8) mod 16, per nibble
    }
    uint32_t* hs_dev;
    hipMalloc(&hs_dev, hsigned.size() * 4);
    hipMemcpy(hs_dev, hsigned.data(), hsigned.size() * 4, hipMemcpyHostToDevice);

    // int4 activation: quantise the row to 4 bits per group of 8, packed
    // four per int32 (signed).
    std::vector<int32_t> ha4((size_t)ROWS * K / 8);
    for (int r = 0; r < ROWS; ++r) {
      for (int g = 0; g < K / 8; ++g) {
        float amax = 0.f;
        for (int i = 0; i < 8; ++i)
          amax = fmaxf(amax, fabsf((float)ha[r * K + g * 8 + i]));
        float sc = amax / 7.0f;
        if (sc <= 0.f) sc = 1.f;
        uint32_t packed = 0;
        for (int i = 0; i < 8; ++i) {
          int q = (int)lrintf((float)ha[r * K + g * 8 + i] / sc);
          q = q < -8 ? -8 : (q > 7 ? 7 : q);
          packed |= ((uint32_t)(q & 0xF)) << (4 * i);
        }
        ha4[(size_t)r * (K / 8) + g] = (int32_t)packed;
      }
    }
    int32_t* ha4_dev;
    hipMalloc(&ha4_dev, ha4.size() * 4);
    hipMemcpy(ha4_dev, ha4.data(), ha4.size() * 4, hipMemcpyHostToDevice);

    hipEvent_t t0, t1; hipEventCreate(&t0); hipEventCreate(&t1);
    for (int i = 0; i < 5; ++i)
      loop_i4_dot8<<<blocks, threads>>>(hs_dev, ha4_dev, out, N, K, 0);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int i = 0; i < 50; ++i)
      loop_i4_dot8<<<blocks, threads>>>(hs_dev, ha4_dev, out, N, K, 0);
    hipEventRecord(t1); hipEventSynchronize(t1);
    float ms; hipEventElapsedTime(&ms, t0, t1); ms /= 50;
    double d = ms / a;
    printf("  %-28s %8.3f ms   weight traffic %6.2f MiB  -> %6.1f GB/s\n",
           "(d) int4 signed -> dot8 [W4A4]", ms,
           (double)K * N * 0.5 / 1048576.0,
           ((double)K * N * 0.5 / 1048576.0) / (ms / 1000.0));
    printf("\n  (d)/(a) = %.2fx   <- the W4A4 route, at the SAME 4 bits/weight\n", d);
    if (d < 1.0) printf("  => the W4A4 route is FASTER than today at no extra VRAM.\n");
  }

  printf("\n  (b)/(a) = %.2fx    (c)/(a) = %.2fx\n", b / a, c / a);
  printf("  a faster int8 path needs (c) < (a); the ceiling (b) is %.2fx\n", b / a);
  printf("\n  NOTE the working set above: %d MiB of int4 weights. The MI50's L2\n",
         (int)((double)K * N * 0.5 / 1048576.0));
  printf("  is 4 MiB, so a small N measures L2 bandwidth, not HBM. The real\n");
  printf("  prefill reads the whole expert weight set, which is far larger,\n");
  printf("  so these ratios are an UPPER bound on the win (the arithmetic is\n");
  printf("  cheaper when the data is HBM-bound).\n");
  return 0;
}
