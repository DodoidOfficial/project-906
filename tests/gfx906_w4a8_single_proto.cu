// Standalone prototype of bradgharrison/mi50-vllm's single-layout W4A8 stack
// (tile [K/32][N][16B], cheap nibble mask/shift, fused M=1 quant, rows8, pg44)
// adapted to our toolchain with tied inline-asm v_dot4_i32_i8.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>

#define LO_NIB 0x0F0F0F0Fu

__device__ __forceinline__ int32_t dot4_acc(int32_t a, int32_t b, int32_t acc) {
  asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
  return acc;
}

__device__ __forceinline__ void expand_u4_to_u8(uint32_t w4, uint32_t& lo, uint32_t& hi) {
  lo = w4 & 0x0F0F0F0Fu;
  hi = (w4 >> 4) & 0x0F0F0F0Fu;
}

template <int M>
__device__ __forceinline__ void chunk_step(int (&acc)[M], const uint4 b_w4,
                                           const int* __restrict__ A32, int Kq, int kq) {
  uint32_t l0,h0,l1,h1,l2,h2,l3,h3;
  expand_u4_to_u8(b_w4.x,l0,h0); expand_u4_to_u8(b_w4.y,l1,h1);
  expand_u4_to_u8(b_w4.z,l2,h2); expand_u4_to_u8(b_w4.w,l3,h3);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const int4 a0 = *reinterpret_cast<const int4*>(A32 + m * Kq + kq);
    const int4 a1 = *reinterpret_cast<const int4*>(A32 + m * Kq + kq + 4);
    acc[m] = dot4_acc(a0.x, (int32_t)l0, acc[m]);
    acc[m] = dot4_acc(a0.y, (int32_t)h0, acc[m]);
    acc[m] = dot4_acc(a0.z, (int32_t)l1, acc[m]);
    acc[m] = dot4_acc(a0.w, (int32_t)h1, acc[m]);
    acc[m] = dot4_acc(a1.x, (int32_t)l2, acc[m]);
    acc[m] = dot4_acc(a1.y, (int32_t)h2, acc[m]);
    acc[m] = dot4_acc(a1.z, (int32_t)l3, acc[m]);
    acc[m] = dot4_acc(a1.w, (int32_t)h3, acc[m]);
  }
}

// ---- natural-order activation quantiser + per-128-group rowsum (port) ----
__global__ void actquant_rsg_k(const __half* __restrict__ X, int8_t* __restrict__ AQ,
                               __half* __restrict__ AS, int* __restrict__ RSG, int M, int K) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const __half* xrow = X + (long)m * K;
  int8_t* arow = AQ + (long)m * K;
  const int tx = threadIdx.x;
  const int K8 = K >> 3, NG = K >> 7;
  float rmax = 0.f;
  for (int i = tx; i < K8; i += 256) {
    const float4 v = *(const float4*)(xrow + i * 8);
    const __half2 h01 = *reinterpret_cast<const __half2*>(&v.x);
    const __half2 h23 = *reinterpret_cast<const __half2*>(&v.y);
    const __half2 h45 = *reinterpret_cast<const __half2*>(&v.z);
    const __half2 h67 = *reinterpret_cast<const __half2*>(&v.w);
    rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))));
    rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23))));
    rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h45)), fabsf(__high2float(h45))));
    rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h67)), fabsf(__high2float(h67))));
  }
  __shared__ float part[256];
  __shared__ float wsum[4];
  part[tx] = rmax;
  __syncthreads();
  if (tx < 4) { float v=0.f; for(int j=tx;j<256;j+=4) v=fmaxf(v,part[j]); wsum[tx]=v; }
  __syncthreads();
  if (tx == 0) wsum[0] = fmaxf(fmaxf(wsum[0],wsum[1]), fmaxf(wsum[2],wsum[3]));
  __syncthreads();
  const float rmax_all = wsum[0];
  const float scale = (rmax_all > 0.f) ? rmax_all / 127.f : 1.f;
  const float inv = 1.f / scale;
  if (tx == 0) AS[m] = __float2half(scale);
  __shared__ int gpart[256];
  for (int g = tx; g < NG; g += 256) gpart[g] = 0;
  __syncthreads();
  for (int i = tx; i < K8; i += 256) {
    const float4 v = *(const float4*)(xrow + i * 8);
    const __half2 h01 = *reinterpret_cast<const __half2*>(&v.x);
    const __half2 h23 = *reinterpret_cast<const __half2*>(&v.y);
    const __half2 h45 = *reinterpret_cast<const __half2*>(&v.z);
    const __half2 h67 = *reinterpret_cast<const __half2*>(&v.w);
    int32_t q[2]; int8_t* pq = (int8_t*)q;
    pq[0]=(int8_t)__float2int_rn(__low2float(h01)*inv);
    pq[1]=(int8_t)__float2int_rn(__high2float(h01)*inv);
    pq[2]=(int8_t)__float2int_rn(__low2float(h23)*inv);
    pq[3]=(int8_t)__float2int_rn(__high2float(h23)*inv);
    pq[4]=(int8_t)__float2int_rn(__low2float(h45)*inv);
    pq[5]=(int8_t)__float2int_rn(__high2float(h45)*inv);
    pq[6]=(int8_t)__float2int_rn(__low2float(h67)*inv);
    pq[7]=(int8_t)__float2int_rn(__high2float(h67)*inv);
    *(int2*)(arow + i * 8) = *(const int2*)q;
    const int s8 = pq[0]+pq[1]+pq[2]+pq[3]+pq[4]+pq[5]+pq[6]+pq[7];
    atomicAdd(&gpart[i >> 4], s8);
  }
  __syncthreads();
  for (int g = tx; g < NG; g += 256) RSG[(long)m * NG + g] = gpart[g];
}

// ---- lane-per-column GEMV, gs128 (M exact template) ----
template <int M, int W>
__global__ void __launch_bounds__(64 * W)
gemv_lc_gs_k(const int8_t* __restrict__ A, const uint4* __restrict__ B,
             const __half* __restrict__ As, const __half* __restrict__ Bs,
             const __half* __restrict__ Ws, const int* __restrict__ rsg,
             __half* __restrict__ C, int Mact, int N, int K) {
  const int lane = threadIdx.x & 63;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int n = blockIdx.x * 64 + lane;
  const int nchunk = K / (32 * W);
  const int kc0 = wave * nchunk;
  const int Kq = K >> 2, NG = K >> 7;
  const int nl = (n < N) ? n : 0;
  const uint4* bp = B + (long)kc0 * N + nl;
  int acc[M]; float accf[M];
#pragma unroll
  for (int m = 0; m < M; ++m) { acc[m]=0; accf[m]=0.f; }
  for (int c = 0; c + 4 <= nchunk; c += 4) {
    uint4 b[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) { b[u] = *bp; bp += N; }
#pragma unroll
    for (int u = 0; u < 4; ++u)
      chunk_step<M>(acc, b[u], reinterpret_cast<const int*>(A), Kq, 8 * (kc0 + c + u));
    const int g = (kc0 + c) >> 2;
    const float wsv = __half2float(Ws[(long)g * N + nl]);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      accf[m] += (float)(acc[m] - 8 * rsg[m * NG + g]) * wsv;
      acc[m] = 0;
    }
  }
  __shared__ float sred[W][M][64];
#pragma unroll
  for (int m = 0; m < M; ++m) sred[wave][m][lane] = accf[m];
  __syncthreads();
  for (int o = threadIdx.x; o < M * 64; o += 64 * W) {
    const int m = o >> 6, l = o & 63, nn = blockIdx.x * 64 + l;
    float sf = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) sf += sred[w][m][l];
    if (nn < N && m < Mact)
      C[(long)m * N + nn] = __float2half(sf * __half2float(As[m]) * __half2float(Bs[nn]));
  }
}

// ---- M=1 fused quant+GEMV (port) ----
template <int W>
__global__ void __launch_bounds__(64 * W)
gemv_1_fq_k(const __half* __restrict__ X, const uint4* __restrict__ B,
            const __half* __restrict__ Bs, const __half* __restrict__ Ws,
            __half* __restrict__ C, int N, int K) {
  const int tid = threadIdx.x, lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int n = blockIdx.x * 64 + lane;
  const int nchunk = K / (32 * W), kc0 = wave * nchunk, NG = K >> 7;
  const int nl = (n < N) ? n : 0;
  extern __shared__ int8_t smem[];
  int8_t* saq = smem; int* sg = reinterpret_cast<int*>(smem + K);
  {
    const int K8 = K >> 3; float rmax = 0.f;
    for (int i = tid; i < K8; i += 64 * W) {
      const float4 v = *(const float4*)(X + i * 8);
      const __half2 h01 = *reinterpret_cast<const __half2*>(&v.x);
      const __half2 h23 = *reinterpret_cast<const __half2*>(&v.y);
      const __half2 h45 = *reinterpret_cast<const __half2*>(&v.z);
      const __half2 h67 = *reinterpret_cast<const __half2*>(&v.w);
      rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))));
      rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23))));
      rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h45)), fabsf(__high2float(h45))));
      rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h67)), fabsf(__high2float(h67))));
    }
    __shared__ float part[64 * 16]; __shared__ float wsum[64];
    part[tid] = rmax; __syncthreads();
    if (tid < 64) { float v=0.f; for(int j=tid;j<64*W;j+=64) v=fmaxf(v,part[j]); wsum[tid]=v; }
    __syncthreads();
    if (tid == 0) { float v=0.f; for(int j=0;j<64;++j) v=fmaxf(v,wsum[j]); wsum[0]=v; }
    __syncthreads();
    const float scale = (wsum[0] > 0.f) ? wsum[0] / 127.f : 1.f;
    const float inv = 1.f / scale;
    int8_t* myaq = saq + kc0 * 32;
    const int elems = nchunk * 32;
    for (int i4 = lane * 4; i4 < elems; i4 += 64 * 4) {
      const float2 v = *(const float2*)(X + kc0 * 32 + i4);
      const __half2 h01 = *reinterpret_cast<const __half2*>(&v.x);
      const __half2 h23 = *reinterpret_cast<const __half2*>(&v.y);
      int32_t q; int8_t* pq = (int8_t*)&q;
      pq[0]=(int8_t)__float2int_rn(__low2float(h01)*inv);
      pq[1]=(int8_t)__float2int_rn(__high2float(h01)*inv);
      pq[2]=(int8_t)__float2int_rn(__low2float(h23)*inv);
      pq[3]=(int8_t)__float2int_rn(__high2float(h23)*inv);
      *(int32_t*)(myaq + i4) = q;
    }
    __syncthreads();
    const int ng_w = nchunk >> 2;
    int* mysg = sg + (kc0 >> 2);
    for (int g = lane; g < ng_w; g += 64) {
      int s = 0; const int8_t* p = myaq + g * 128;
#pragma unroll
      for (int i = 0; i < 128; ++i) s += (int)p[i];
      mysg[g] = s;
    }
    __syncthreads();
    int acc = 0; float accf = 0.f;
    const uint4* bp = B + (long)kc0 * N + nl;
    for (int c = 0; c + 4 <= nchunk; c += 4) {
      uint4 b[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) { b[u] = *bp; bp += N; }
      const int* A32 = reinterpret_cast<const int*>(myaq + c * 32);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int4 a0 = *reinterpret_cast<const int4*>(A32 + u * 8);
        const int4 a1 = *reinterpret_cast<const int4*>(A32 + u * 8 + 4);
        uint32_t l0,h0,l1,h1,l2,h2,l3,h3;
        expand_u4_to_u8(b[u].x,l0,h0); expand_u4_to_u8(b[u].y,l1,h1);
        expand_u4_to_u8(b[u].z,l2,h2); expand_u4_to_u8(b[u].w,l3,h3);
        acc = dot4_acc(a0.x,(int32_t)l0,acc);
        acc = dot4_acc(a0.y,(int32_t)h0,acc);
        acc = dot4_acc(a0.z,(int32_t)l1,acc);
        acc = dot4_acc(a0.w,(int32_t)h1,acc);
        acc = dot4_acc(a1.x,(int32_t)l2,acc);
        acc = dot4_acc(a1.y,(int32_t)h2,acc);
        acc = dot4_acc(a1.z,(int32_t)l3,acc);
        acc = dot4_acc(a1.w,(int32_t)h3,acc);
      }
      const int gl = c >> 2;
      const float wsv = __half2float(Ws[(long)((kc0 >> 2) + gl) * N + nl]);
      accf += (float)(acc - 8 * mysg[gl]) * wsv;
      acc = 0;
    }
    __shared__ float sred[W][64];
    sred[wave][lane] = accf;
    __syncthreads();
    if (tid < 64) {
      float sf = 0.f;
#pragma unroll
      for (int w = 0; w < W; ++w) sf += sred[w][tid];
      const int nn = blockIdx.x * 64 + tid;
      if (nn < N) C[nn] = __float2half(sf * scale * __half2float(Bs[nn]));
    }
  }
}

// ---- BM=8 row-tiled GEMV (M=9..64) ----
template <int BM, int W>
__global__ void __launch_bounds__(64 * W)
gemv_rows_k(const int8_t* __restrict__ A, const uint4* __restrict__ B,
            const __half* __restrict__ As, const __half* __restrict__ Bs,
            const __half* __restrict__ Ws, const int* __restrict__ rsg,
            __half* __restrict__ C, int Mact, int N, int K) {
  const int row0 = blockIdx.y * BM;
  if (row0 >= Mact) return;
  const int active = (Mact - row0 < BM) ? (Mact - row0) : BM;
  const int lane = threadIdx.x & 63;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int n = blockIdx.x * 64 + lane;
  const int nchunk = K / (32 * W), kc0 = wave * nchunk;
  const int Kq = K >> 2, NG = K >> 7;
  const int nl = (n < N) ? n : 0;
  const uint4* bp = B + (long)kc0 * N + nl;
  const int8_t* Ar = A + (long)row0 * K;
  const int* rs = rsg + (long)row0 * NG;
  const __half* as = As + row0;
  __half* Cr = C + (long)row0 * N;
  int acc[BM]; float accf[BM];
#pragma unroll
  for (int m = 0; m < BM; ++m) { acc[m]=0; accf[m]=0.f; }
  for (int c = 0; c + 4 <= nchunk; c += 4) {
    uint4 b[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) { b[u] = *bp; bp += N; }
#pragma unroll
    for (int u = 0; u < 4; ++u)
      chunk_step<BM>(acc, b[u], reinterpret_cast<const int*>(Ar), Kq, 8 * (kc0 + c + u));
    const int g = (kc0 + c) >> 2;
    const float wsv = __half2float(Ws[(long)g * N + nl]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      accf[m] += (float)(acc[m] - 8 * rs[m * NG + g]) * wsv;
      acc[m] = 0;
    }
  }
  __shared__ float sred[W][BM][64];
#pragma unroll
  for (int m = 0; m < BM; ++m) sred[wave][m][lane] = accf[m];
  __syncthreads();
  for (int o = threadIdx.x; o < BM * 64; o += 64 * W) {
    const int m = o >> 6, l = o & 63, nn = blockIdx.x * 64 + l;
    float sf = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) sf += sred[w][m][l];
    if (nn < N && m < active)
      Cr[(long)m * N + nn] = __float2half(sf * __half2float(as[m]) * __half2float(Bs[nn]));
  }
}

// ---- per-group staging GEMM <4,4> (port; tied asm + launch_bounds minBlocks=2) ----
template <int TM, int TN, int WPB>
__global__ void __launch_bounds__(256, WPB)
pg44_k(const int8_t* __restrict__ A, const uint4* __restrict__ B,
       const __half* __restrict__ As, const __half* __restrict__ Bs,
       const __half* __restrict__ Ws, const int* __restrict__ rsg,
       __half* __restrict__ C, int M, int N, int K) {
  const int CM = 16 * TM, CN = 16 * TN;
  constexpr int CNSH = (TN == 4) ? 6 : 7;
  const int bm = blockIdx.x * CM, bn = blockIdx.y * CN;
  const int tx = threadIdx.x, tm = tx >> 4, tn = tx & 15;
  __shared__ int sA[CM * 33], sB[CN * 33];
  const int Kq = K >> 2, G = K >> 7;
  const int32_t* A32 = reinterpret_cast<const int32_t*>(A);
  int acc[TM][TN]; float part[TM][TN];
#pragma unroll
  for (int i=0;i<TM;i++)
#pragma unroll
    for (int j=0;j<TN;j++) part[i][j]=0.f;
  int areg[TM], breg[TN], areg_n[TM], breg_n[TN];
  for (int g = 0; g < G; g++) {
    const int kt = g * 32;
    __syncthreads();
    for (int idx = tx; idx < ((CM > CN ? CM : CN) * 8); idx += 256) {
      int r = idx >> 3, q4 = (idx & 7) * 4;
      if (r < CM) {
        int row = bm + r;
        if (row < M) *(int4*)&sA[r * 33 + q4] = *(const int4*)&A32[(long)row * Kq + kt + q4];
        else *(int4*)&sA[r * 33 + q4] = make_int4(0,0,0,0);
      }
    }
    for (int idx = tx; idx < CN * 4; idx += 256) {
      const int r = idx & (CN - 1), c4 = idx >> CNSH, col = bn + r;
      uint4 p = (col < N) ? B[(long)(g * 4 + c4) * N + col] : make_uint4(0,0,0,0);
      int* dst = &sB[r * 33 + c4 * 8];
      dst[0]=(int)( p.x      & LO_NIB); dst[1]=(int)((p.x>>4)&LO_NIB);
      dst[2]=(int)( p.y      & LO_NIB); dst[3]=(int)((p.y>>4)&LO_NIB);
      dst[4]=(int)( p.z      & LO_NIB); dst[5]=(int)((p.z>>4)&LO_NIB);
      dst[6]=(int)( p.w      & LO_NIB); dst[7]=(int)((p.w>>4)&LO_NIB);
    }
    __syncthreads();
#pragma unroll
    for (int i=0;i<TM;i++)
#pragma unroll
      for (int j=0;j<TN;j++) acc[i][j]=0;
#pragma unroll
    for (int i=0;i<TM;i++) areg_n[i] = sA[(tm*TM+i)*33+0];
#pragma unroll
    for (int j=0;j<TN;j++) breg_n[j] = sB[(tn*TN+j)*33+0];
#pragma unroll 16
    for (int kk = 0; kk < 32; kk++) {
#pragma unroll
      for (int i=0;i<TM;i++) areg[i]=areg_n[i];
#pragma unroll
      for (int j=0;j<TN;j++) breg[j]=breg_n[j];
      if (kk+1<32) {
#pragma unroll
        for (int i=0;i<TM;i++) areg_n[i]=sA[(tm*TM+i)*33+kk+1];
#pragma unroll
        for (int j=0;j<TN;j++) breg_n[j]=sB[(tn*TN+j)*33+kk+1];
      }
#pragma unroll
      for (int i=0;i<TM;i++)
#pragma unroll
        for (int j=0;j<TN;j++) acc[i][j]=dot4_acc(areg[i],breg[j],acc[i][j]);
    }
#pragma unroll
    for (int i=0;i<TM;i++) {
      const int mr = bm + tm*TM + i;
      if (mr >= M) break;
      const int rgs = rsg[(long)mr * G + g];
#pragma unroll
      for (int j=0;j<TN;j++) {
        const int nc = bn + tn*TN + j;
        if (nc >= N) break;
        part[i][j] += (float)(acc[i][j] - 8 * rgs) * __half2float(Ws[(long)g * N + nc]);
      }
    }
  }
  const int m0 = bm + tm*TM, n0 = bn + tn*TN;
#pragma unroll
  for (int i=0;i<TM;i++) {
    if (m0+i >= M) break;
    const float asi = __half2float(As[m0+i]);
#pragma unroll
    for (int j=0;j<TN;j++) {
      if (n0+j >= N) break;
      C[(long)(m0+i)*N + n0+j] = __float2half(part[i][j] * asi * __half2float(Bs[n0+j]));
    }
  }
}

// ---- host helpers ----
static int pick_W(int K, int N) {
  (void)N;
  static const int cand[6] = {16,12,10,8,5,4};
  for (int i=0;i<6;i++) {
    int W=cand[i];
    if (64*W>1024) continue;
    if (K % (32*W)) continue;
    int nchunk=K/(32*W);
    if (nchunk % 4) continue;
    return W;
  }
  return 4;
}

template <int M>
static void launch_gemv(const int8_t* A, const uint4* B, const __half* As,
                        const __half* Bs, const __half* Ws, const int* rsg,
                        __half* C, int Mact, int N, int K, hipStream_t s) {
  const int W = pick_W(K,N);
  dim3 g((N+63)/64), b(64*W);
#define LW(WW) gemv_lc_gs_k<M,WW><<<g,b,0,s>>>(A,B,As,Bs,Ws,rsg,C,Mact,N,K)
  switch(W){case 16:LW(16);break;case 12:LW(12);break;case 10:LW(10);break;case 8:LW(8);break;case 5:LW(5);break;default:LW(4);break;}
#undef LW
}
static void launch_rows8(const int8_t* A, const uint4* B, const __half* As,
                         const __half* Bs, const __half* Ws, const int* rsg,
                         __half* C, int Mact, int N, int K, hipStream_t s) {
  const int W = 4; // brad: rows path best W=4
  dim3 g((N+63)/64, (Mact+7)/8), b(64*W);
  gemv_rows_k<8,W><<<g,b,0,s>>>(A,B,As,Bs,Ws,rsg,C,Mact,N,K);
}
static void launch_pg(const int8_t* A, const uint4* B, const __half* As,
                      const __half* Bs, const __half* Ws, const int* rsg,
                      __half* C, int M, int N, int K, hipStream_t s) {
  dim3 g((M+63)/64, (N+63)/64), b(256);
  pg44_k<4,4,2><<<g,b,0,s>>>(A,B,As,Bs,Ws,rsg,C,M,N,K);
}

static void build_tile(const std::vector<uint32_t>& raw, int K, int N,
                       std::vector<uint8_t>& tile) {
  const int Kq = K/8; // raw [Kq][N]
  tile.assign((size_t)(K/32) * N * 16, 0);
  for (int c=0;c<K/32;c++)
    for (int n=0;n<N;n++) {
      uint8_t* dst = &tile[((size_t)c*N+n)*16];
      for (int wj=0;wj<4;wj++) {
        uint32_t w = raw[(size_t)(c*4+wj)*N + n];
        uint32_t b0=w&0xFF, b1=(w>>8)&0xFF, b2=(w>>16)&0xFF, b3=(w>>24)&0xFF;
        uint8_t m0=(uint8_t)((b0&0xF)|((b2&0xF)<<4));
        uint8_t m1=(uint8_t)(((b0>>4)&0xF)|(b2&0xF0));
        uint8_t m2=(uint8_t)((b1&0xF)|((b3&0xF)<<4));
        uint8_t m3=(uint8_t)(((b1>>4)&0xF)|(b3&0xF0));
        dst[wj*4+0]=m0; dst[wj*4+1]=m1; dst[wj*4+2]=m2; dst[wj*4+3]=m3;
      }
    }
}

static void cpu_ref(const std::vector<uint32_t>& raw, const std::vector<half>& ws,
                    const std::vector<half>& x, int M, int N, int K,
                    std::vector<float>& out) {
  const int G=K/128;
  out.assign((size_t)M*N,0.f);
  std::vector<float> aq((size_t)M*K), as((size_t)M);
  for (int m=0;m<M;m++) {
    // brad's W4A8 stack uses ONE per-token activation scale over the whole row;
    // rsg carries only the per-128-group zero-point correction.
    float amax=0.f;
    for (int i=0;i<K;i++) amax=fmaxf(amax,fabsf(__half2float(x[(size_t)m*K+i])));
    float sc=amax>0?amax/127.f:1.f; as[m]=sc;
    for (int i=0;i<K;i++) {
      int q=(int)lrintf(__half2float(x[(size_t)m*K+i])/sc);
      q=q>127?127:(q<-127?-127:q);
      aq[(size_t)m*K+i]=(float)q;
    }
  }
  for (int m=0;m<M;m++)
    for (int n=0;n<N;n++) {
      double total=0.0;
      for (int g=0;g<G;g++) {
        long isum=0;
        for (int k=0;k<128;k++) {
          int kk=g*128+k;
          uint32_t w=raw[(size_t)(kk/8)*N+n];
          int nib=(int)((w>>(4*(kk%8)))&0xF);
          isum += (long)(nib-8) * (long)aq[(size_t)m*K+kk];
        }
        total += (double)isum * (double)__half2float(ws[(size_t)g*N+n]) * (double)as[m];
      }
      out[(size_t)m*N+n]=(float)total;
    }
}

static int run_case(int M, int N, int K) {
  const int G=K/128;
  srand(42+M*7+N+K);
  std::vector<uint32_t> raw((size_t)(K/8)*N);
  for (auto& w: raw) w = (uint32_t)rand() | ((uint32_t)rand()<<16);
  std::vector<half> ws((size_t)G*N), x((size_t)M*K), bs(N, __float2half(1.f));
  for (auto& v: ws) v=__float2half((float)(rand()%2000+100)*1e-4f);
  for (auto& v: x) v=__float2half((float)(rand()%2001-1000)*1e-3f);
  std::vector<float> ref; cpu_ref(raw, ws, x, M, N, K, ref);
  std::vector<uint8_t> tile; build_tile(raw,K,N,tile);
  std::vector<half> as((size_t)M), out((size_t)M*N);
  std::vector<int32_t> rsg((size_t)M*G);
  int8_t* daq; half *dws,*dx,*dbs,*das,*dout; uint4* db; int32_t* drsg;
  hipMalloc(&db, tile.size()); hipMemcpy(db,tile.data(),tile.size(),hipMemcpyHostToDevice);
  hipMalloc(&dws, ws.size()*2); hipMemcpy(dws,ws.data(),ws.size()*2,hipMemcpyHostToDevice);
  hipMalloc(&dx, x.size()*2); hipMemcpy(dx,x.data(),x.size()*2,hipMemcpyHostToDevice);
  hipMalloc(&dbs, N*2); hipMemcpy(dbs,bs.data(),N*2,hipMemcpyHostToDevice);
  hipMalloc(&das, (size_t)M*2); hipMalloc(&dout, (size_t)M*N*2);
  hipMalloc(&daq, (size_t)M*K); hipMalloc(&drsg, (size_t)M*G*4);
  if (M == 1) {
    int W = pick_W(K,N);
    size_t shmem=(size_t)K+(size_t)G*sizeof(int);
    switch(W){case 16: gemv_1_fq_k<16><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;
      case 12: gemv_1_fq_k<12><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;
      case 10: gemv_1_fq_k<10><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;
      case 8: gemv_1_fq_k<8><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;
      case 5: gemv_1_fq_k<5><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;
      default: gemv_1_fq_k<4><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;}
  } else {
    actquant_rsg_k<<<M,256>>>(dx,daq,das,drsg,M,K);
    if (M <= 8) {
      switch(M){
        case 2: launch_gemv<2>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);break;
        case 3: launch_gemv<3>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);break;
        case 4: launch_gemv<4>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);break;
        case 5: launch_gemv<5>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);break;
        case 6: launch_gemv<6>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);break;
        case 7: launch_gemv<7>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);break;
        case 8: launch_gemv<8>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);break;
        default: launch_gemv<1>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);break;
      }
    } else if (M <= 64) launch_rows8(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);
    else launch_pg(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);
  }
  hipDeviceSynchronize();
  hipMemcpy(out.data(),dout,out.size()*2,hipMemcpyDeviceToHost);
  double max_abs=0,max_ref=0;
  for (size_t i=0;i<out.size();i++) {
    double g=__half2float(out[i]), r=ref[i];
    max_abs=fmax(max_abs,fabs(g-r)); max_ref=fmax(max_ref,fabs(r));
  }
  double rel=max_abs/fmax(max_ref,1e-9);
  printf("  M=%d N=%d K=%d rel=%.3e\n",M,N,K,rel);
  hipFree(db);hipFree(dws);hipFree(dx);hipFree(dbs);hipFree(das);hipFree(dout);hipFree(daq);hipFree(drsg);
  return rel<5e-3?0:1;
}

static double bench_shape(int M,int N,int K,int reps,const char* tag) {
  const int G=K/128;
  std::vector<uint8_t> tile((size_t)(K/32)*N*16, 0x12);
  std::vector<half> ws((size_t)G*N, __float2half(0.01f));
  std::vector<half> x((size_t)M*K, __float2half(0.01f));
  std::vector<half> bs(N, __float2half(1.f));
  uint4* db; half *dws,*dx,*dbs,*das,*dout; int8_t* daq; int32_t* drsg;
  hipMalloc(&db,tile.size()); hipMemcpy(db,tile.data(),tile.size(),hipMemcpyHostToDevice);
  hipMalloc(&dws,ws.size()*2); hipMemcpy(dws,ws.data(),ws.size()*2,hipMemcpyHostToDevice);
  hipMalloc(&dx,x.size()*2); hipMemcpy(dx,x.data(),x.size()*2,hipMemcpyHostToDevice);
  hipMalloc(&dbs,N*2); hipMemcpy(dbs,bs.data(),N*2,hipMemcpyHostToDevice);
  hipMalloc(&das,(size_t)M*2); hipMalloc(&dout,(size_t)M*N*2);
  hipMalloc(&daq,(size_t)M*K); hipMalloc(&drsg,(size_t)M*G*4);
  auto one = [&]() {
    if (M==1) {
      int W=pick_W(K,N); size_t shmem=(size_t)K+(size_t)G*sizeof(int);
      switch(W){case 16: gemv_1_fq_k<16><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;
        case 12: gemv_1_fq_k<12><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;
        case 10: gemv_1_fq_k<10><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;
        case 8: gemv_1_fq_k<8><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;
        case 5: gemv_1_fq_k<5><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;
        default: gemv_1_fq_k<4><<<(N+63)/64,64*W,shmem>>>(dx,db,dbs,dws,dout,N,K);break;}
    } else {
      actquant_rsg_k<<<M,256>>>(dx,daq,das,drsg,M,K);
      if (M==2) launch_gemv<2>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);
      else if (M==3) launch_gemv<3>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);
      else if (M==4) launch_gemv<4>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);
      else if (M==8) launch_gemv<8>(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);
      else if (M<=64) launch_rows8(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);
      else launch_pg(daq,db,das,dbs,dws,drsg,dout,M,N,K,0);
    }
  };
  for (int i=0;i<5;i++) one(); hipDeviceSynchronize();
  hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
  hipEventRecord(e0); for (int i=0;i<reps;i++) one(); hipEventRecord(e1);
  hipEventSynchronize(e1); float ms=0; hipEventElapsedTime(&ms,e0,e1); ms/=reps;
  printf("  %-28s M=%2d N=%5d K=%d: %8.2f us\n",tag,M,N,K,ms*1000);
  hipFree(db);hipFree(dws);hipFree(dx);hipFree(dbs);hipFree(das);hipFree(dout);hipFree(daq);hipFree(drsg);
  return ms*1000;
}

int main() {
  printf("=== correctness ===\n");
  int fail=0;
  for (int M: {1,2,3,4,8,16,32}) fail += run_case(M,256,512);
  fail += run_case(70,256,512);
  printf("correctness %s (%d)\n", fail?"FAIL":"PASS", fail);
  printf("=== benchmark (full stack: actquant+gemm) ===\n");
  struct S{int N,K;const char* tag;};
  S shapes[]={{2048,4096,"shared gate/up"},{1536,4096,"MLA q_a"},{4096,4096,"MLA o_proj"},
              {6144,4096,"dense MLP"},{38720,4096,"lm_head"}};
  for (auto& s: shapes) {
    for (int M: {1,2,3,4,8,16,64,2048}) bench_shape(M,s.N,s.K,20,s.tag);
  }
  return fail?1:0;
}
