
// gfx906-hip-trace: where does HOST time go in a HIP process?
//
// Why this exists: on this box kernel-level GPU tracing is unavailable through
// rocprofiler-sdk (it collects zero records here, see
// docs/gfx906/FINDINGS-why-no-kernel-profiler.md), and the step timer can only say
// "the step took N ms of host time" -- which is exactly the number that misled us
// (150 ms read as GPU time, then 34 ms read as a 4.4x win while throughput moved 18%).
// This shim needs no profiler, no rocprofiler and no privilege: it interposes the HIP
// entry points that cost host time and reports counts, means and maxima. It answers,
// directly, "a graph replay is ONE launch, so what is the host spending 150 ms on?"
//
// Usage:
//   LD_PRELOAD=/home/user/build/libgfx906_hip_trace.so \
//   GFX906_HIP_TRACE_EVERY=2000 GFX906_HIP_TRACE_FILE=/tmp/hiptrace.txt <cmd>
// Stats print every N launches and once at exit. Never wrap a measurement you care
// about without checking the counts: an interposed-symbol miss shows as n=0.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <time.h>
#include <stdatomic.h>
#include <hip/hip_runtime_api.h>

enum { CAT_LAUNCH, CAT_GRAPH_LAUNCH, CAT_SYNC, CAT_MEMCPY, CAT_MEMSET, CAT_EVENT, CAT_N };
static const char *CATNAMES[CAT_N] =
    {"launch", "graph_launch", "sync", "memcpy", "memset", "event"};

static _Atomic unsigned long long cnt[CAT_N];
static _Atomic unsigned long long tot[CAT_N];
static _Atomic unsigned long long mx[CAT_N];
static _Atomic unsigned long long since;
static long long report_every = 0;
static FILE *out = NULL;
static int inited = 0;

static long long now_ns(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}
static void note(int c, long long dt) {
    atomic_fetch_add(&cnt[c], 1ULL);
    atomic_fetch_add(&tot[c], (unsigned long long)dt);
    unsigned long long p = atomic_load(&mx[c]);
    while ((unsigned long long)dt > p &&
           !atomic_compare_exchange_weak(&mx[c], &p, (unsigned long long)dt)) {}
}
static void dump(const char *why) {
    if (!out) out = stderr;
    fprintf(out, "[hip-trace] %s\n", why);
    for (int i = 0; i < CAT_N; ++i) {
        unsigned long long c = atomic_load(&cnt[i]);
        if (!c) continue;
        unsigned long long t = atomic_load(&tot[i]);
        fprintf(out, "  %-13s n=%-9llu total=%9.1f ms  mean=%8.2f us  max=%9.2f us\n",
                CATNAMES[i], c, t / 1e6, (double)t / (double)c / 1e3,
                atomic_load(&mx[i]) / 1e3);
    }
    fflush(out);
}
__attribute__((destructor)) static void fini(void) { dump("final"); }
static void init(void) {
    if (inited) return;
    inited = 1;
    const char *e = getenv("GFX906_HIP_TRACE_EVERY");
    report_every = e ? atoll(e) : 0;
    const char *p = getenv("GFX906_HIP_TRACE_FILE");
    if (p && *p) out = fopen(p, "w");
}
static void after_launch(void) {
    if (report_every &&
        atomic_fetch_add(&since, 1ULL) % (unsigned long long)report_every
        == (unsigned long long)report_every - 1) dump("periodic");
}

/* Resolve on first use; a miss returns the real symbol's absence, not a crash. */
#define WRAP(ret, sym, params, call)                                                 \
    typedef ret (*fn_t_##sym) params;                                                \
    static fn_t_##sym real_##sym = NULL;                                             \
    ret sym params {                                                                 \
        if (!real_##sym) {                                                           \
            real_##sym = (fn_t_##sym)dlsym(RTLD_NEXT, #sym);                         \
            if (!real_##sym) return (call);                                          \
        }                                                                            \
        init();

WRAP(hipError_t, hipGraphLaunch, (hipGraphExec_t g, hipStream_t st), HIP_ERROR_NOT_INITIALIZED)
    long long t0 = now_ns();
    hipError_t rc = real_hipGraphLaunch(g, st);
    note(CAT_GRAPH_LAUNCH, now_ns() - t0); return rc;
}
WRAP(hipError_t, hipStreamSynchronize, (hipStream_t st), HIP_ERROR_NOT_INITIALIZED)
    long long t0 = now_ns();
    hipError_t rc = real_hipStreamSynchronize(st);
    note(CAT_SYNC, now_ns() - t0); return rc;
}
WRAP(hipError_t, hipDeviceSynchronize, (void), HIP_ERROR_NOT_INITIALIZED)
    long long t0 = now_ns();
    hipError_t rc = real_hipDeviceSynchronize();
    note(CAT_SYNC, now_ns() - t0); return rc;
}
WRAP(hipError_t, hipMemcpyAsync,
     (void *d, const void *s, size_t n, hipMemcpyKind k, hipStream_t st), HIP_ERROR_NOT_INITIALIZED)
    long long t0 = now_ns();
    hipError_t rc = real_hipMemcpyAsync(d, s, n, k, st);
    note(CAT_MEMCPY, now_ns() - t0); return rc;
}
WRAP(hipError_t, hipMemsetAsync, (void *d, int v, size_t n, hipStream_t st), HIP_ERROR_NOT_INITIALIZED)
    long long t0 = now_ns();
    hipError_t rc = real_hipMemsetAsync(d, v, n, st);
    note(CAT_MEMSET, now_ns() - t0); return rc;
}
WRAP(hipError_t, hipEventRecord, (hipEvent_t e, hipStream_t st), HIP_ERROR_NOT_INITIALIZED)
    long long t0 = now_ns();
    hipError_t rc = real_hipEventRecord(e, st);
    note(CAT_EVENT, now_ns() - t0); return rc;
}

/* ---- launches -------------------------------------------------------------
 * Written out explicitly rather than through WRAP/END: an earlier edit of this
 * file silently deleted the macro-generated launch wrappers, and a tracer that
 * quietly stops counting launches is worse than no tracer. Counting is verified
 * against a known workload by tools/gfx906_fence/test_hip_trace.py.
 */
typedef hipError_t (*fn_launch_t)(const void *, dim3, dim3, void **, size_t, hipStream_t);
static fn_launch_t real_launch = NULL;
hipError_t hipLaunchKernel(const void *f, dim3 g, dim3 b, void **a, size_t s, hipStream_t st) {
    if (!real_launch) {
        real_launch = (fn_launch_t)dlsym(RTLD_NEXT, "hipLaunchKernel");
        if (!real_launch) return hipErrorNotInitialized;
    }
    init();
    long long t0 = now_ns();
    hipError_t rc = real_launch(f, g, b, a, s, st);
    note(CAT_LAUNCH, now_ns() - t0);
    after_launch();
    return rc;
}

typedef hipError_t (*fn_extlaunch_t)(const void *, dim3, dim3, void **, size_t, hipStream_t,
                                     hipEvent_t, hipEvent_t, int);
static fn_extlaunch_t real_extlaunch = NULL;
hipError_t hipExtLaunchKernel(const void *f, dim3 g, dim3 b, void **a, size_t s, hipStream_t st,
                              hipEvent_t e1, hipEvent_t e2, int fl) {
    if (!real_extlaunch) {
        real_extlaunch = (fn_extlaunch_t)dlsym(RTLD_NEXT, "hipExtLaunchKernel");
        if (!real_extlaunch) return hipErrorNotInitialized;
    }
    init();
    long long t0 = now_ns();
    hipError_t rc = real_extlaunch(f, g, b, a, s, st, e1, e2, fl);
    note(CAT_LAUNCH, now_ns() - t0);
    after_launch();
    return rc;
}

/* Triton loads compiled cubins and launches through the module API, so a tracer
 * that only wraps hipLaunchKernel would report zero launches for a Triton kernel. */
typedef hipError_t (*fn_modlaunch_t)(hipFunction_t, unsigned, unsigned, unsigned, unsigned,
                                     unsigned, unsigned, unsigned, hipStream_t, void **,
                                     void **);
static fn_modlaunch_t real_modlaunch = NULL;
hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shmem,
                                 hipStream_t st, void **params, void **extra) {
    if (!real_modlaunch) {
        real_modlaunch = (fn_modlaunch_t)dlsym(RTLD_NEXT, "hipModuleLaunchKernel");
        if (!real_modlaunch) return hipErrorNotInitialized;
    }
    init();
    long long t0 = now_ns();
    hipError_t rc = real_modlaunch(f, gx, gy, gz, bx, by, bz, shmem, st, params, extra);
    note(CAT_LAUNCH, now_ns() - t0);
    after_launch();
    return rc;
}

typedef hipError_t (*fn_memcpy_t)(void *, const void *, size_t, hipMemcpyKind);
static fn_memcpy_t real_memcpy = NULL;
hipError_t hipMemcpy(void *d, const void *s, size_t n, hipMemcpyKind k) {
    if (!real_memcpy) {
        real_memcpy = (fn_memcpy_t)dlsym(RTLD_NEXT, "hipMemcpy");
        if (!real_memcpy) return hipErrorNotInitialized;
    }
    init();
    long long t0 = now_ns();
    hipError_t rc = real_memcpy(d, s, n, k);
    note(CAT_MEMCPY, now_ns() - t0);
    return rc;
}

/* The modern launch entry point. torch/rocBLAS launch through this on current HIP,
 * so a tracer wrapping only hipLaunchKernel reports a fraction of the launches --
 * which is exactly the "3 of 40" result that this comment exists to prevent. */
typedef hipError_t (*fn_exlaunchc_t)(const hipLaunchConfig_t *, const void *, void **);
static fn_exlaunchc_t real_exlaunchc = NULL;
hipError_t hipLaunchKernelExC(const hipLaunchConfig_t *cfg, const void *f, void **args) {
    if (!real_exlaunchc) {
        real_exlaunchc = (fn_exlaunchc_t)dlsym(RTLD_NEXT, "hipLaunchKernelExC");
        if (!real_exlaunchc) return hipErrorNotInitialized;
    }
    init();
    long long t0 = now_ns();
    hipError_t rc = real_exlaunchc(cfg, f, args);
    note(CAT_LAUNCH, now_ns() - t0);
    after_launch();
    return rc;
}
