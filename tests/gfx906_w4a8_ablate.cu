// Ablation of the gfx906 W4A8 dense kernel NPT=4 inner loop.
// Isolates: weight load streaming, weight unpack, global activation loads,
// dot4 arithmetic, and LDS activation staging.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "/home/user/vllm-gfx906-mobydick/csrc/rocm/w4a8_gemm_gfx906.cuh"

using namespace vllm::w4a8_gfx906;

// MODE: 0 FULL, 1 NO_UNPACK, 2 NO_DOT, 3 NO_ACT, 4 LOAD_ONLY, 5 ACT_LDS
template <int MODE, int M, int WAVES>
__global__ void __launch_bounds__(64 * WAVES) ablate_kernel(
    const int8_t* __restrict__ aq, const float* __restrict__ ascale,
    const uint32_t* __restrict__ wq, const half* __restrict__ ws,
    const uint32_t* __restrict__ wz, float* __restrict__ partial,
    int N, int K, int groups, int ksplit) {
  constexpr int GS = 128;
  constexpr int BLOCK_COLS = 256;
  const int t = threadIdx.x;
  const int lane = t & 63;
  const int wave = t >> 6;
  const int n0 = blockIdx.x * BLOCK_COLS + lane * 4;
  const int chunk_groups = groups / ksplit;
  const int g0 = blockIdx.y * chunk_groups;
  const int n8 = N / 8;
  const bool active4 = (n0 + 3 < N);

  __shared__ int32_t act_s[WAVES][M][32];  // 128 int8 per token per group

  float facc[M][4];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) facc[m][i] = 0.f;

  for (int g = g0 + wave; g < g0 + chunk_groups; g += WAVES) {
    int z[4];
    float sw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int n = n0 + i;
      if (n < N) {
        if (wz) {
          const uint32_t zw = wz[(size_t)g * n8 + (n >> 3)];
          z[i] = (int)((zw >> (4 * (n & 7))) & 0xF);
        } else z[i] = 8;
        sw[i] = __half2float(ws[(size_t)g * N + n]);
      } else { z[i] = 8; sw[i] = 0.f; }
    }
    const int base_k = g * GS;
    if (MODE == 5) {
      // stage this wave's group activation into LDS
      for (int idx = lane; idx < M * 32; idx += 64) {
        const int m = idx / 32, w = idx % 32;
        act_s[wave][m][w] = ((const int32_t*)(aq + (size_t)m * K + base_k))[w];
      }
      __syncthreads();
    }

    int32_t acc[M][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[m][c] = 0;

#pragma unroll 1
    for (int kk = 0; kk < GS; kk += 8) {
      const int kw = (base_k + kk) >> 3;
      int32_t lo[4], hi[4];
      if (active4) {
        const uint4 v = *(const uint4*)(wq + (size_t)kw * N + n0);
        if (MODE == 1) {
          lo[0] = (int32_t)v.x; lo[1] = (int32_t)v.y;
          lo[2] = (int32_t)v.z; lo[3] = (int32_t)v.w;
          hi[0] = hi[1] = hi[2] = hi[3] = 0x01010101;
        } else if (MODE == 4) {
          acc[0][0] ^= v.x; acc[0][1] ^= v.y; acc[0][2] ^= v.z; acc[0][3] ^= v.w;
          continue;
        } else {
          unpack_w4_shuffled(v.x, lo[0], hi[0]);
          unpack_w4_shuffled(v.y, lo[1], hi[1]);
          unpack_w4_shuffled(v.z, lo[2], hi[2]);
          unpack_w4_shuffled(v.w, lo[3], hi[3]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) lo[i] = hi[i] = 0;
      }
      if (MODE == 4) continue;

#pragma unroll
      for (int m = 0; m < M; ++m) {
        int32_t a0, a1;
        if (MODE == 3) {
          a0 = 0x01010101; a1 = 0x01010101;
        } else if (MODE == 5) {
          a0 = act_s[wave][m][(kk >> 2) + 0];
          a1 = act_s[wave][m][(kk >> 2) + 1];
        } else {
          const int8_t* ap = aq + (size_t)m * K + base_k + kk;
          a0 = *(const int32_t*)(ap + 0);
          a1 = *(const int32_t*)(ap + 4);
        }
        if (MODE == 2) {
          // keep unpack and activation live, no dot
          acc[m][0] += (lo[0] & 0x01010101) + (hi[0] & 0x01010101) + a0 + a1;
          acc[m][1] += (lo[1] & 0x01010101) + (hi[1] & 0x01010101);
          acc[m][2] += (lo[2] & 0x01010101) + (hi[2] & 0x01010101);
          acc[m][3] += (lo[3] & 0x01010101) + (hi[3] & 0x01010101);
        } else {
          gfx906_dot4_i8_ilp4(lo[0], a0, lo[1], a0, lo[2], a0, lo[3], a0,
                              acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
          gfx906_dot4_i8_ilp4(hi[0], a1, hi[1], a1, hi[2], a1, hi[3], a1,
                              acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
        }
      }
    }
    if (MODE == 5) __syncthreads();

#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float sa = ascale[(size_t)m * groups + g];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        facc[m][i] += (float)acc[m][i] * sa * sw[i];
    }
  }

  __shared__ float red[WAVES][64][M][4];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) red[wave][lane][m][i] = facc[m][i];
  __syncthreads();
  if (wave != 0) return;
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < WAVES; ++w) sum += red[w][lane][m][i];
      const int n = n0 + i;
      if (n < N) partial[((size_t)blockIdx.y * M + m) * N + n] = sum;
    }
}

template <int MODE, int M>
static double run_mode(const char* name, const int8_t* daq, const float* dasc,
                       const uint32_t* dwq, const half* dws, const uint32_t* dwz,
                       float* dpart, int N, int K, int ksplit, int reps) {
  const int groups = K / 128;
  dim3 grid((N + 255) / 256, ksplit);
  auto launch = [&]() {
    ablate_kernel<MODE, M, 4><<<grid, 256>>>(daq, dasc, dwq, dws, dwz, dpart,
                                             N, K, groups, ksplit);
  };
  for (int i = 0; i < 5; ++i) launch();
  hipDeviceSynchronize();
  hipEvent_t e0, e1;
  hipEventCreate(&e0); hipEventCreate(&e1);
  hipEventRecord(e0);
  for (int i = 0; i < reps; ++i) launch();
  hipEventRecord(e1);
  hipEventSynchronize(e1);
  float ms = 0;
  hipEventElapsedTime(&ms, e0, e1);
  ms /= reps;
  printf("    %-12s %8.3f us\n", name, ms * 1000.0);
  return ms;
}

int main() {
  struct C { int N, K; const char* name; };
  C cases[] = {{2048, 4096, "K=4096 N=2048"}, {38720, 4096, "K=4096 N=38720"}};
  for (auto& c : cases) {
    const int N = c.N, K = c.K, gs = 128, groups = K / gs, ksplit = 8;
    printf("\n=== %s (ksplit=%d, NPT=4, WAVES=4) ===\n", c.name, ksplit);
    std::vector<uint32_t> hwq((size_t)(K / 8) * N, 0x12345678u);
    std::vector<half> hws((size_t)groups * N, __float2half(0.01f));
    std::vector<uint32_t> hwz((size_t)groups * (N / 8), 0x88888888u);
    uint32_t *dwq, *dwz; half *dws; float *dpart; int8_t *daq; float *dasc;
    hipMalloc(&dwq, hwq.size() * 4);
    hipMalloc(&dws, hws.size() * 2);
    hipMalloc(&dwz, hwz.size() * 4);
    hipMalloc(&dpart, (size_t)ksplit * 4 * N * 4);
    hipMalloc(&daq, (size_t)4 * K);
    hipMalloc(&dasc, (size_t)4 * groups * 4);
    hipMemcpy(dwq, hwq.data(), hwq.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dws, hws.data(), hws.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dwz, hwz.data(), hwz.size() * 4, hipMemcpyHostToDevice);
    hipMemset(daq, 0x01, (size_t)4 * K);
    std::vector<float> hasc(4 * groups, 0.01f);
    hipMemcpy(dasc, hasc.data(), hasc.size() * 4, hipMemcpyHostToDevice);
    for (int M : {1, 4}) {
      printf("  M=%d\n", M);
      if (M == 1) {
        run_mode<0,1>("FULL", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
        run_mode<1,1>("NO_UNPACK", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
        run_mode<2,1>("NO_DOT", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
        run_mode<3,1>("NO_ACT", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
        run_mode<4,1>("LOAD_ONLY", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
        run_mode<5,1>("ACT_LDS", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
      } else {
        run_mode<0,4>("FULL", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
        run_mode<1,4>("NO_UNPACK", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
        run_mode<2,4>("NO_DOT", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
        run_mode<3,4>("NO_ACT", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
        run_mode<4,4>("LOAD_ONLY", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
        run_mode<5,4>("ACT_LDS", daq, dasc, dwq, dws, dwz, dpart, N, K, ksplit, 20);
      }
    }
    hipFree(dwq); hipFree(dws); hipFree(dwz); hipFree(dpart); hipFree(daq); hipFree(dasc);
  }
  return 0;
}
