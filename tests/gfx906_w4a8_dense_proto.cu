// Standalone correctness + benchmark for csrc/rocm/w4a8_gemm_gfx906.cuh.
// Build: see tests/gfx906_w4a8_dense.py.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "/home/user/vllm-gfx906-mobydick/csrc/rocm/w4a8_gemm_gfx906.cuh"

using namespace vllm::w4a8_gfx906;

static inline int orig_k_to_shift(int i) {
  // Exllama shuffle_4bit_8: original k i -> bit shift.
  static const int sh[8] = {0, 16, 4, 20, 8, 24, 12, 28};
  return sh[i];
}

static inline uint32_t pack_word_shuffled(const int q[8]) {
  uint32_t w = 0;
  for (int i = 0; i < 8; ++i) w |= (uint32_t)(q[i] & 0xF) << orig_k_to_shift(i);
  return w;
}

static inline int unpack_word_shuffled(uint32_t w, int k) {
  return (int)((w >> orig_k_to_shift(k)) & 0xF);
}

static inline float h2f(half h) { return __half2float(h); }

static void cpu_reference(const half* x, const uint32_t* wq,
                          const half* ws, const uint32_t* wz, int M, int N,
                          int K, int gs, std::vector<float>& out) {
  const int groups = K / gs;
  out.assign((size_t)M * N, 0.f);
  std::vector<float> aq((size_t)M * K);
  std::vector<float> as((size_t)M * groups);
  for (int m = 0; m < M; ++m) {
    for (int g = 0; g < groups; ++g) {
      float amax = 0.f;
      for (int i = 0; i < gs; ++i)
        amax = fmaxf(amax, fabsf(h2f(x[(size_t)m * K + g * gs + i])));
      const float inv = amax > 0.f ? 127.f / amax : 0.f;
      as[(size_t)m * groups + g] = amax / 127.f;
      for (int i = 0; i < gs; ++i) {
        int q = (int)lrintf(h2f(x[(size_t)m * K + g * gs + i]) * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        aq[(size_t)m * K + g * gs + i] = (float)q;
      }
    }
  }
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double total = 0.0;
      for (int g = 0; g < groups; ++g) {
        int z = 8;
        if (wz) {
          const uint32_t zw = wz[(size_t)g * (N / 8) + (n >> 3)];
          z = (int)((zw >> (4 * (n & 7))) & 0xF);
        }
        int64_t isum = 0;
        for (int k = 0; k < gs; ++k) {
          const int kk = g * gs + k;
          const uint32_t qw = wq[(size_t)(kk / 8) * N + n];
          const int qwv = unpack_word_shuffled(qw, kk % 8);
          isum += (int64_t)(qwv - z) * (int64_t)lrintf(aq[(size_t)m * K + kk]);
        }
        total += (double)isum * (double)as[(size_t)m * groups + g] *
                 (double)h2f(ws[(size_t)g * N + n]);
      }
      out[(size_t)m * N + n] = (float)total;
    }
  }
}

struct Shape {
  int M, N, K, gs, ksplit;
};

static int run_case(const Shape& s, bool explicit_zeros, bool verbose) {
  const int M = s.M, N = s.N, K = s.K, gs = s.gs, ksplit = s.ksplit;
  const int groups = K / gs;
  srand(123 + M * 17 + N + K);

  std::vector<uint32_t> hwq((size_t)(K / 8) * N);
  for (auto& w : hwq) {
    int q[8];
    for (int i = 0; i < 8; ++i) q[i] = rand() % 16;
    w = pack_word_shuffled(q);
  }
  std::vector<half> hws((size_t)groups * N);
  for (auto& v : hws) v = __float2half((float)(rand() % 1000 + 100) * 1e-4f);
  std::vector<uint32_t> hwz;
  if (explicit_zeros) {
    hwz.assign((size_t)groups * (N / 8), 0x88888888u);
  }
  std::vector<half> hx((size_t)M * K);
  for (auto& v : hx) v = __float2half((float)(rand() % 2001 - 1000) * 1e-3f);

  std::vector<float> ref;
  cpu_reference(hx.data(), hwq.data(), hws.data(),
                explicit_zeros ? hwz.data() : nullptr, M, N, K, gs, ref);

  half *dx = nullptr, *dws = nullptr, *dout = nullptr;
  uint32_t *dwq = nullptr, *dwz = nullptr;
  int8_t* daq = nullptr;
  float *dasc = nullptr, *dpart = nullptr;
  int32_t* dasum = nullptr;
  hipMalloc(&dx, hx.size() * 2);
  hipMalloc(&dwq, hwq.size() * 4);
  hipMalloc(&dws, hws.size() * 2);
  if (explicit_zeros) hipMalloc(&dwz, hwz.size() * 4);
  hipMalloc(&dout, (size_t)M * N * 2);
  hipMalloc(&daq, (size_t)M * K);
  hipMalloc(&dasc, (size_t)M * groups * 4);
  hipMalloc(&dasum, (size_t)M * groups * 4);
  if (ksplit > 1) hipMalloc(&dpart, (size_t)ksplit * M * N * 4);

  hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice);
  hipMemcpy(dwq, hwq.data(), hwq.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dws, hws.data(), hws.size() * 2, hipMemcpyHostToDevice);
  if (explicit_zeros)
    hipMemcpy(dwz, hwz.data(), hwz.size() * 4, hipMemcpyHostToDevice);

  bool ok = w4a8_dense_launch(dx, dwq, dws, explicit_zeros ? dwz : nullptr,
                              dout, dpart, daq, dasc, dasum, M, N, K, gs, ksplit, 0);
  if (!ok) {
    printf("launch returned false for M=%d N=%d K=%d ksplit=%d\n", M, N, K,
           ksplit);
    return 2;
  }
  hipDeviceSynchronize();
  std::vector<half> hout((size_t)M * N);
  hipMemcpy(hout.data(), dout, hout.size() * 2, hipMemcpyDeviceToHost);

  double max_abs = 0, max_ref = 0, mean_abs = 0;
  for (size_t i = 0; i < hout.size(); ++i) {
    const double g = h2f(hout[i]);
    const double r = ref[i];
    const double d = fabs(g - r);
    max_abs = fmax(max_abs, d);
    max_ref = fmax(max_ref, fabs(r));
    mean_abs += d;
  }
  mean_abs /= hout.size();
  const double rel = max_abs / fmax(max_ref, 1e-9);
  if (verbose) {
    printf("  M=%d N=%d K=%d zeros=%s ksplit=%d: max_abs=%.3e rel=%.3e mean=%.3e\n",
           M, N, K, explicit_zeros ? "explicit" : "null", ksplit, max_abs, rel,
           mean_abs);
  }
  // The only expected difference is fp16 output rounding of a sum of ~K
  // terms (~1e-3 relative); a layout/scale error is O(1).
  const bool pass = rel < 5e-3;
  hipFree(dx); hipFree(dwq); hipFree(dws); if (dwz) hipFree(dwz);
  hipFree(dout); hipFree(daq); hipFree(dasc); hipFree(dasum); if (dpart) hipFree(dpart);
  return pass ? 0 : 1;
}

static double bench_shape(int M, int N, int K, int gs, int ksplit, int reps,
                          bool zeros, double* gbps_out) {
  const int groups = K / gs;
  std::vector<uint32_t> hwq((size_t)(K / 8) * N, 0x12345678u);
  std::vector<half> hws((size_t)groups * N, __float2half(0.01f));
  std::vector<uint32_t> hwz;
  if (zeros) hwz.assign((size_t)groups * (N / 8), 0x88888888u);
  std::vector<half> hx((size_t)M * K, __float2half(0.01f));

  half *dx, *dws, *dout;
  uint32_t *dwq, *dwz = nullptr;
  int8_t* daq;
  float *dasc, *dpart = nullptr;
  int32_t* dasum;
  hipMalloc(&dx, hx.size() * 2);
  hipMalloc(&dwq, hwq.size() * 4);
  hipMalloc(&dws, hws.size() * 2);
  if (zeros) hipMalloc(&dwz, hwz.size() * 4);
  hipMalloc(&dout, (size_t)M * N * 2);
  hipMalloc(&daq, (size_t)M * K);
  hipMalloc(&dasc, (size_t)M * groups * 4);
  hipMalloc(&dasum, (size_t)M * groups * 4);
  if (ksplit > 1) hipMalloc(&dpart, (size_t)ksplit * M * N * 4);
  hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice);
  hipMemcpy(dwq, hwq.data(), hwq.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dws, hws.data(), hws.size() * 2, hipMemcpyHostToDevice);
  if (zeros) hipMemcpy(dwz, hwz.data(), hwz.size() * 4, hipMemcpyHostToDevice);

  auto one = [&]() {
    w4a8_dense_launch(dx, dwq, dws, zeros ? dwz : nullptr, dout, dpart, daq,
                      dasc, dasum, M, N, K, gs, ksplit, 0);
  };
  // pre-quantise once so we can time dense+reduce alone
  w4a8_quantize_act_kernel<<<(M * groups + 3) / 4, 256>>>(dx, daq, dasc, dasum, K, gs, groups, M * groups);
  for (int i = 0; i < 5; ++i) one();
  hipDeviceSynchronize();
  hipEvent_t e0, e1;
  hipEventCreate(&e0); hipEventCreate(&e1);
  hipEventRecord(e0);
  for (int i = 0; i < reps; ++i) one();
  hipEventRecord(e1);
  hipEventSynchronize(e1);
  float ms = 0;
  hipEventElapsedTime(&ms, e0, e1);
  ms /= reps;
  const double bytes = (double)K * N * 0.5 + (double)groups * N * 2.0 +
                       (zeros ? (double)groups * (N / 8) * 4.0 : 0.0);
  *gbps_out = bytes / (ms * 1e6);
  auto one_dense = [&]() {
    w4a8_dense_prequant_launch(daq, dasc, dasum, dwq, dws,
                               zeros ? dwz : nullptr, dout, dpart, M, N, K, gs,
                               ksplit, 0);
  };
  for (int i = 0; i < 5; ++i) one_dense();
  hipDeviceSynchronize();
  hipEventRecord(e0);
  for (int i = 0; i < reps; ++i) one_dense();
  hipEventRecord(e1);
  hipEventSynchronize(e1);
  float ms_d = 0;
  hipEventElapsedTime(&ms_d, e0, e1);
  ms_d /= reps;
  if (getenv("W4A8_BENCH_DETAIL")) {
    printf("    detail M=%d ksplit=%d: total=%.3f ms dense=%.3f ms quant+alloc=%.3f ms\n",
           M, ksplit, ms, ms_d, ms - ms_d);
  }
  hipFree(dx); hipFree(dwq); hipFree(dws); if (dwz) hipFree(dwz);
  hipFree(dout); hipFree(daq); hipFree(dasc); hipFree(dasum); if (dpart) hipFree(dpart);
  return ms;
}

int main() {
  printf("=== correctness ===\n");
  int failures = 0;
  for (int M : {1, 2, 3, 4}) {
    for (bool zeros : {false, true}) {
      for (int ks : {1}) {
        failures += run_case({M, 256, 512, 128, ks}, zeros, true);
      }
    }
  }
  // one larger shape
  failures += run_case({3, 1024, 4096, 128, 8}, false, true);
  printf("correctness: %s (%d failures)\n", failures ? "FAIL" : "PASS",
         failures);

  printf("\n=== benchmark (full launch: quant + dense + reduce) ===\n");
  struct NS { int N, K; const char* name; };
  NS shapes[] = {
      {2048, 4096, "shared gate/up (K=4096,N=2048)"},
      {4096, 2048, "shared down    (K=2048,N=4096)"},
      {1536, 4096, "MLA q_a        (K=4096,N=1536)"},
      {4096, 4096, "MLA o_proj     (K=4096,N=4096)"},
      {38720, 4096, "lm_head        (K=4096,N=38720)"},
      {6144, 4096, "dense MLP up   (K=4096,N=6144)"},
  };
  for (auto& sh : shapes) {
    printf("\n-- %s\n", sh.name);
    for (int M = 1; M <= 4; ++M) {
      int best_ks = 1;
      double best_ms = 1e9, best_gbps = 0;
      for (int ks : {1, 2, 4, 8, 16}) {
        if ((sh.K / 128) % ks != 0) continue;
        if (((sh.K / 128) / ks) % 4 != 0) continue;
        double gbps = 0;
        double ms = bench_shape(M, sh.N, sh.K, 128, ks, 20, false, &gbps);
        if (ms < best_ms) {
          best_ms = ms; best_gbps = gbps; best_ks = ks;
        }
      }
      printf("  M=%d best ksplit=%2d: %8.3f ms  %6.1f GB/s (weights+scales)\n",
             M, best_ks, best_ms, best_gbps);
    }
  }
  return failures ? 1 : 0;
}
