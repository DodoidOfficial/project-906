// Standalone prototype: lossless single-layout W4A8 direct-indexed routed-MoE
// gemm1 for gfx906. Layout: [E][K/32][N][16B] uint8 tile (same bytes as int4)
// + fp16 [E][K/128][N] scales. Activation: per-token int8 + per-128-group rowsum.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>
#include <chrono>

#define LO_NIB 0x0F0F0F0Fu

__device__ __forceinline__ int32_t dot4_acc(int32_t a, int32_t b, int32_t acc) {
  asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
  return acc;
}
__device__ __forceinline__ void expand_u4_to_u8(uint32_t w4, uint32_t& lo, uint32_t& hi) {
  lo = w4 & LO_NIB;
  hi = (w4 >> 4) & LO_NIB;
}

__device__ __forceinline__ void chunk_step(int& acc, const uint4 b_w4,
                                           const int* __restrict__ A32, int kq) {
  uint32_t l0,h0,l1,h1,l2,h2,l3,h3;
  expand_u4_to_u8(b_w4.x,l0,h0); expand_u4_to_u8(b_w4.y,l1,h1);
  expand_u4_to_u8(b_w4.z,l2,h2); expand_u4_to_u8(b_w4.w,l3,h3);
  const int4 a0 = *reinterpret_cast<const int4*>(A32 + kq);
  const int4 a1 = *reinterpret_cast<const int4*>(A32 + kq + 4);
  acc = dot4_acc(a0.x,(int32_t)l0,acc);
  acc = dot4_acc(a0.y,(int32_t)h0,acc);
  acc = dot4_acc(a0.z,(int32_t)l1,acc);
  acc = dot4_acc(a0.w,(int32_t)h1,acc);
  acc = dot4_acc(a1.x,(int32_t)l2,acc);
  acc = dot4_acc(a1.y,(int32_t)h2,acc);
  acc = dot4_acc(a1.z,(int32_t)l3,acc);
  acc = dot4_acc(a1.w,(int32_t)h3,acc);
}

__global__ void actquant_moe_k(const __half* __restrict__ X, int8_t* __restrict__ AQ,
                               __half* __restrict__ AS, int* __restrict__ RSG,
                               int M, int K) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tx = threadIdx.x;
  const __half* xrow = X + (long)m * K;
  int8_t* arow = AQ + (long)m * K;
  __shared__ float part[256];
  float rmax = 0.f;
  for (int i = tx; i < K; i += 256) {
    float v = fabsf(__half2float(xrow[i]));
    rmax = fmaxf(rmax, v);
  }
  part[tx] = rmax;
  __syncthreads();
  if (tx < 64) {
    float v = 0.f;
    for (int j = tx; j < 256; j += 64) v = fmaxf(v, part[j]);
    part[tx] = v;
  }
  __syncthreads();
  if (tx == 0) {
    float v = 0.f;
    for (int j = 0; j < 64; ++j) v = fmaxf(v, part[j]);
    part[0] = v;
  }
  __syncthreads();
  const float rmax_all = part[0];
  const float scale_f = (rmax_all > 0.f) ? rmax_all / 127.f : 1.f;
  const __half scale_h = __float2half_rn(scale_f);
  const float scale = __half2float(scale_h);
  const float inv = 1.f / scale;
  if (tx == 0) AS[m] = scale_h;
  for (int i = tx; i < K; i += 256) {
    int q = __float2int_rn(__half2float(xrow[i]) * inv);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    arow[i] = (int8_t)q;
  }
  __syncthreads();
  const int NG = K >> 7;
  for (int g = tx; g < NG; g += 256) {
    int s = 0;
    const int8_t* p = arow + g * 128;
    for (int i = 0; i < 128; ++i) s += (int)p[i];
    RSG[(long)m * NG + g] = s;
  }
}

// One CTA (one wave, 64 lanes) per (slot, column block). NPT columns/lane.
template <int NPT, int K>
__global__ void __launch_bounds__(64)
moe_gemm1_w4a8_k(const int8_t* __restrict__ AQ, const __half* __restrict__ AS,
                 const int32_t* __restrict__ RSG, const uint8_t* __restrict__ TILE,
                 const __half* __restrict__ WS, const int32_t* __restrict__ topk_ids,
                 __half* __restrict__ OUT, int M, int TOPK, int N) {
  static_assert(K % 128 == 0);
  constexpr int NG = K / 128;
  constexpr int NTILES = K / 32;
  const int slot = blockIdx.x;
  const int blk = blockIdx.y;
  const int lane = threadIdx.x;
  const int token = slot / TOPK;
  const int expert = topk_ids[slot];
  const int n0 = blk * (64 * NPT) + lane * NPT;

  __shared__ int32_t sA[K / 4];
  __shared__ int32_t sRSG[NG];
  const int* A32 = reinterpret_cast<const int*>(AQ + (long)token * K);
  for (int i = lane; i < K / 4; i += 64) sA[i] = A32[i];
  for (int g = lane; g < NG; g += 64) sRSG[g] = RSG[(long)token * NG + g];
  __syncthreads();

  __half* out = OUT + (long)slot * N;
  if (expert < 0) {
    for (int i = 0; i < NPT; ++i) out[n0 + i] = __float2half_rn(0.f);
    return;
  }
  const uint8_t* etile = TILE + (long)expert * NTILES * N * 16;
  const __half* ews = WS + (long)expert * NG * N;
  float accf[NPT];
  #pragma unroll
  for (int i = 0; i < NPT; ++i) accf[i] = 0.f;

  for (int g = 0; g < NG; ++g) {
    int dacc[NPT];
    #pragma unroll
    for (int i = 0; i < NPT; ++i) dacc[i] = 0;
    const int rs = sRSG[g];
    // Prefetch all 4 tiles of this 128-K group before consuming: 4x16B per
    // column in flight per lane instead of one, for more HBM MLP.
    uint4 bw[4][NPT];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int ti = g * 4 + t;
      #pragma unroll
      for (int i = 0; i < NPT; ++i) {
        const int n = n0 + i;
        const uint8_t* tp = etile + ((long)ti * N + n) * 16;
        bw[t][i] = *reinterpret_cast<const uint4*>(tp);
      }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int ti = g * 4 + t;
      #pragma unroll
      for (int i = 0; i < NPT; ++i) {
        chunk_step(dacc[i], bw[t][i], sA, ti * 8);
      }
    }
    #pragma unroll
    for (int i = 0; i < NPT; ++i) {
      const float wsv = __half2float(ews[(long)g * N + n0 + i]);
      accf[i] += (float)(dacc[i] - 8 * rs) * wsv;
    }
  }
  const float as = __half2float(AS[token]);
  #pragma unroll
  for (int i = 0; i < NPT; ++i) {
    out[n0 + i] = __float2half_rn(accf[i] * as);
  }
}

// prototype host-side tile builder from raw nibbles nib[k,n] in 0..15
static void build_tile_from_raw(const std::vector<uint8_t>& raw_nib, int E, int K, int N,
                                std::vector<uint8_t>& tile) {
  tile.assign((size_t)E * (K / 32) * N * 16, 0);
  for (int e = 0; e < E; ++e)
    for (int c = 0; c < K / 32; ++c)
      for (int n = 0; n < N; ++n) {
        uint8_t* dst = &tile[(((size_t)e * (K / 32) + c) * N + n) * 16];
        for (int wj = 0; wj < 4; ++wj) {
          uint32_t w = 0;
          for (int b = 0; b < 8; ++b) {
            int kk = (c * 4 + wj) * 8 + b;
            uint8_t nib = raw_nib[(((size_t)e * K + kk) * N) + n] & 0xF;
            w |= (uint32_t)nib << (4 * b);
          }
          uint32_t b0 = w & 0xFF, b1 = (w >> 8) & 0xFF, b2 = (w >> 16) & 0xFF, b3 = (w >> 24) & 0xFF;
          uint8_t m0 = (uint8_t)((b0 & 0xF) | ((b2 & 0xF) << 4));
          uint8_t m1 = (uint8_t)(((b0 >> 4) & 0xF) | (b2 & 0xF0));
          uint8_t m2 = (uint8_t)((b1 & 0xF) | ((b3 & 0xF) << 4));
          uint8_t m3 = (uint8_t)(((b1 >> 4) & 0xF) | (b3 & 0xF0));
          dst[wj * 4 + 0] = m0; dst[wj * 4 + 1] = m1;
          dst[wj * 4 + 2] = m2; dst[wj * 4 + 3] = m3;
        }
      }
}

static void cpu_ref(const std::vector<uint8_t>& raw_nib, const std::vector<half>& ws,
                    const std::vector<half>& X, const std::vector<int32_t>& topk_ids,
                    int M, int TOPK, int E, int K, int N, std::vector<float>& out) {
  out.assign((size_t)M * TOPK * N, 0.f);
  std::vector<int8_t> aq((size_t)M * K);
  std::vector<float> asc(M);
  for (int m = 0; m < M; ++m) {
    float amax = 0.f;
    for (int k = 0; k < K; ++k) amax = fmaxf(amax, fabsf(__half2float(X[(size_t)m * K + k])));
    float sf = amax > 0 ? amax / 127.f : 1.f;
    float sh = __half2float(__float2half_rn(sf));
    asc[m] = sh;
    for (int k = 0; k < K; ++k) {
      int q = (int)lrintf(__half2float(X[(size_t)m * K + k]) / sh);
      q = q > 127 ? 127 : (q < -127 ? -127 : q);
      aq[(size_t)m * K + k] = (int8_t)q;
    }
  }
  const int NG = K / 128;
  for (int slot = 0; slot < M * TOPK; ++slot) {
    int token = slot / TOPK;
    int e = topk_ids[slot];
    if (e < 0) continue;
    for (int n = 0; n < N; ++n) {
      double tot = 0.0;
      for (int g = 0; g < NG; ++g) {
        long s = 0;
        for (int k = 0; k < 128; ++k) {
          int kk = g * 128 + k;
          int nib = raw_nib[(((size_t)e * K + kk) * N) + n];
          s += (long)(nib - 8) * (long)aq[(size_t)token * K + kk];
        }
        tot += (double)s * (double)__half2float(ws[((size_t)e * NG + g) * N + n]);
      }
      out[(size_t)slot * N + n] = (float)(tot * asc[token]);
    }
  }
}

template <int NPT>
static double bench_shape(int M, int TOPK, int E, int K, int N, int reps,
                          const uint8_t* dtile, const half* dws,
                          const half* dx, const int32_t* dtopk,
                          int8_t* daq, half* das, int32_t* drsg, half* dout,
                          const char* tag) {
  const int em = M * TOPK;
  const int nblk = N / (64 * NPT);
  auto one = [&]() {
    actquant_moe_k<<<M, 256>>>(dx, daq, das, drsg, M, K);
    dim3 grid(em, nblk);
    moe_gemm1_w4a8_k<NPT, 4096><<<grid, 64>>>(daq, das, drsg, dtile, dws, dtopk, dout, M, TOPK, N);
  };
  for (int i = 0; i < 20; ++i) one();
  hipDeviceSynchronize();
  hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
  hipEventRecord(e0);
  for (int i = 0; i < reps; ++i) one();
  hipEventRecord(e1); hipEventSynchronize(e1);
  float ms = 0; hipEventElapsedTime(&ms, e0, e1);
  double us = ms * 1000.0 / reps;
  printf("  %-10s NPT=%d: %8.2f us  bytes=%.1fMB eff=%.0f GB/s\n", tag, NPT, us,
         (double)em * K * N / 2 / 1e6,
         (double)em * K * N / 2 / (us * 1e-6) / 1e9);
  hipEventDestroy(e0); hipEventDestroy(e1);
  return us;
}

int main() {
  // ---- correctness on a small shape ----
  {
    const int M=3, TOPK=8, E=8, K=512, N=256;
    const int em=M*TOPK, NG=K/128;
    srand(7);
    std::vector<uint8_t> raw((size_t)E*K*N), tile;
    for (auto& b : raw) b = (uint8_t)(rand() & 0xF);
    build_tile_from_raw(raw, E, K, N, tile);
    std::vector<half> ws((size_t)E*NG*N), x((size_t)M*K);
    for (auto& v : ws) v = __float2half((float)(rand()%200+20)*1e-4f);
    for (auto& v : x) v = __float2half((float)(rand()%2001-1000)*1e-3f);
    std::vector<int32_t> topk(M*TOPK);
    for (int i=0;i<M;++i) for (int j=0;j<TOPK;++j) topk[i*TOPK+j] = rand()%E;
    std::vector<float> ref; cpu_ref(raw, ws, x, topk, M, TOPK, E, K, N, ref);

    uint8_t* dtile; half *dws,*dx,*das,*dout; int32_t* dtopk; int8_t* daq; int32_t* drsg;
    hipMalloc(&dtile, tile.size());
    hipMemcpy(dtile, tile.data(), tile.size(), hipMemcpyHostToDevice);
    hipMalloc(&dws, ws.size()*2); hipMemcpy(dws, ws.data(), ws.size()*2, hipMemcpyHostToDevice);
    hipMalloc(&dx, x.size()*2); hipMemcpy(dx, x.data(), x.size()*2, hipMemcpyHostToDevice);
    hipMalloc(&dtopk, topk.size()*4); hipMemcpy(dtopk, topk.data(), topk.size()*4, hipMemcpyHostToDevice);
    hipMalloc(&daq, (size_t)M*K); hipMalloc(&das, M*2); hipMalloc(&drsg, (size_t)M*NG*4);
    hipMalloc(&dout, (size_t)em*N*2);
    actquant_moe_k<<<M,256>>>(dx, daq, das, drsg, M, K);
    dim3 grid(em, N/(64*2));
    moe_gemm1_w4a8_k<2, 512><<<grid, 64>>>(daq, das, drsg, dtile, dws, dtopk, dout, M, TOPK, N);
    hipDeviceSynchronize();
    std::vector<half> got((size_t)em*N);
    hipMemcpy(got.data(), dout, got.size()*2, hipMemcpyDeviceToHost);
    double max_abs=0, max_ref=0;
    for (size_t i=0;i<got.size();++i) {
      double g=__half2float(got[i]), r=ref[i];
      max_abs=fmax(max_abs,fabs(g-r)); max_ref=fmax(max_ref,fabs(r));
    }
    printf("correctness small: max_abs=%.3e max_ref=%.3e rel=%.3e %s\n", max_abs, max_ref,
           max_abs/fmax(max_ref,1e-9), (max_abs/fmax(max_ref,1e-9) < 5e-3) ? "PASS":"FAIL");
    hipFree(dtile); hipFree(dws); hipFree(dx); hipFree(dtopk); hipFree(daq); hipFree(das); hipFree(drsg); hipFree(dout);
  }

  // ---- benchmark real GLM MoE gemm1 shape ----
  const int M=3, TOPK=8, E=288, K=4096, N=1024, NG=K/128, em=M*TOPK;
  uint8_t* dtile; half *dws,*dx,*das,*dout; int32_t* dtopk; int8_t* daq; int32_t* drsg;
  size_t tile_bytes=(size_t)E*(K/32)*N*16;
  hipMalloc(&dtile, tile_bytes); hipMemset(dtile, 0x55, tile_bytes);
  hipMalloc(&dws, (size_t)E*NG*N*2); hipMemset(dws, 0x3c, (size_t)E*NG*N*2); // arbitrary fp16
  hipMalloc(&dx, (size_t)M*K*2); hipMemset(dx, 0x3c, (size_t)M*K*2);
  std::vector<int32_t> topk(M*TOPK); srand(3);
  for (int i=0;i<M;++i) for (int j=0;j<TOPK;++j) topk[i*TOPK+j]=(i*TOPK+j)*7 % E;
  hipMalloc(&dtopk, topk.size()*4); hipMemcpy(dtopk, topk.data(), topk.size()*4, hipMemcpyHostToDevice);
  hipMalloc(&daq, (size_t)M*K); hipMalloc(&das, M*2); hipMalloc(&drsg, (size_t)M*NG*4);
  hipMalloc(&dout, (size_t)em*N*2);
  printf("benchmark real shape M=%d TOPK=%d E=%d K=%d N=%d:\n", M, TOPK, E, K, N);
  bench_shape<1>(M,TOPK,E,K,N,100,dtile,dws,dx,dtopk,daq,das,drsg,dout,"w4a8");
  bench_shape<2>(M,TOPK,E,K,N,100,dtile,dws,dx,dtopk,daq,das,drsg,dout,"w4a8");
  bench_shape<4>(M,TOPK,E,K,N,100,dtile,dws,dx,dtopk,daq,das,drsg,dout,"w4a8");
  {
    // gemm-only vs actquant-only (NPT=1)
    const int nblk = N / 64;
    auto timeit=[&](auto fn)->double {
      for (int i=0;i<20;++i) fn();
      hipDeviceSynchronize();
      hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
      hipEventRecord(e0); for (int i=0;i<100;++i) fn(); hipEventRecord(e1);
      hipEventSynchronize(e1); float ms=0; hipEventElapsedTime(&ms,e0,e1);
      hipEventDestroy(e0); hipEventDestroy(e1); return ms*10.0; // us/call for 100 reps
    };
    double t_act = timeit([&](){ actquant_moe_k<<<M,256>>>(dx,daq,das,drsg,M,K); });
    double t_gemm= timeit([&](){ dim3 grid(em,nblk); moe_gemm1_w4a8_k<1,4096><<<grid,64>>>(daq,das,drsg,dtile,dws,dtopk,dout,M,TOPK,N); });
    printf("  split: actquant=%.2f us  gemm1_NPT1=%.2f us  total=%.2f us\n", t_act, t_gemm, t_act+t_gemm);
  }
  return 0;
}
