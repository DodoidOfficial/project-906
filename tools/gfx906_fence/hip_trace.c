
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
#include <time.h>
#include <stdatomic.h>
#include <pthread.h>
#include <unistd.h>
#include <hip/hip_runtime_api.h>

enum { CAT_LAUNCH, CAT_GRAPH_LAUNCH, CAT_SYNC, CAT_MEMCPY, CAT_MEMSET, CAT_EVENT, CAT_N };
static const char *CATNAMES[CAT_N] =
    {"launch", "graph_launch", "sync", "memcpy", "memset", "event"};

/* Kernel-name census. WHY: the 20261123-0239 window measured 555,724 eager launches per
 * rank (~1,111 per decode step) inside a step that cudagraph stats insist is FULL-graphed.
 * Counts without names cannot answer "which 1,111 kernels", so the shim learns the name of
 * each distinct function pointer exactly once (dladdr) and then only hits a table.
 * Off by default: dladdr under LD_PRELOAD costs more than the ~1 us launch it measures, so
 * a census run and a timing run are DIFFERENT runs. Never quote launch timings from a census
 * pass -- that is the same self-inflicted confound as the 16 KB profiler stub.
 */
static _Atomic unsigned long long cnt[CAT_N];
static _Atomic unsigned long long tot[CAT_N];
static _Atomic unsigned long long mx[CAT_N];

/* Per-call samples, so the report can state percentiles rather than only means.
 * WHY THIS EXISTS AND NOT JUST TOTALS: a total needs a denominator (how many steps?)
 * and every denominator on this box has been a trap -- ms/step must never be divided by
 * acceptance length to invent a throughput, and the shim cannot know the step count.
 * A percentile per call category needs no denominator: "the median hipGraphLaunch
 * blocked 140 ms" is a complete statement about host behaviour on its own.
 * Capped: past CAP the counts stay exact and only sampling stops, and the dump says so.
 */
#define GFX906_HIP_TRACE_CAP 100000
static double *samples[CAT_N];
static _Atomic unsigned long long nsamp[CAT_N];
static pthread_mutex_t samp_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic unsigned long long since;
static long long report_every = 0;
static FILE *out = NULL;
static int inited = 0;

#define CEN_MAX 512
typedef struct { const void *p; const char *name; unsigned long long n; } cen_t;
static cen_t cen[CEN_MAX];
static _Atomic unsigned cen_count;
static _Atomic unsigned long long cen_overflow;
static int census_on = 0;
static pthread_mutex_t cen_lock = PTHREAD_MUTEX_INITIALIZER;

static void census(const void *p) {
    if (!census_on || !p) return;
    pthread_mutex_lock(&cen_lock);
    unsigned n = atomic_load(&cen_count);
    for (unsigned i = 0; i < n; ++i) {
        if (cen[i].p == p) { cen[i].n++; pthread_mutex_unlock(&cen_lock); return; }
    }
    if (n < CEN_MAX) {
        Dl_info di; const char *nm = NULL;
        if (dladdr(p, &di) && di.dli_sname) nm = di.dli_sname;
        cen[n].p = p;
        cen[n].name = nm ? nm : "(unresolved)";
        cen[n].n = 1;
        atomic_store(&cen_count, n + 1);
    } else {
        atomic_fetch_add(&cen_overflow, 1ULL);
    }
    pthread_mutex_unlock(&cen_lock);
}

static void dump_census(void) {
    unsigned n = atomic_load(&cen_count);
    if (!n) return;
    unsigned order[CEN_MAX];
    for (unsigned i = 0; i < n; ++i) order[i] = i;
    for (unsigned i = 0; i < n; ++i)          /* n<=512, insertion-ish sort is fine here */
        for (unsigned j = i + 1; j < n; ++j)
            if (cen[order[j]].n > cen[order[i]].n) { unsigned t = order[i]; order[i] = order[j]; order[j] = t; }
    fprintf(out, "  census (%u distinct functions%s):\n", n,
            atomic_load(&cen_overflow) ? ", overflowed -- tail not counted" : "");
    for (unsigned i = 0; i < n && i < 12; ++i)
        fprintf(out, "    %-9llu  %.90s\n", cen[order[i]].n, cen[order[i]].name);
}


static long long now_ns(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}
static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double pct(int c, double q) {
    unsigned long long n = atomic_load(&nsamp[c]);
    if (!n || !samples[c]) return 0.0;
    if (n > GFX906_HIP_TRACE_CAP) n = GFX906_HIP_TRACE_CAP;
    double *tmp = malloc(sizeof(double) * (size_t)n);
    if (!tmp) return 0.0;
    memcpy(tmp, samples[c], sizeof(double) * (size_t)n);
    qsort(tmp, (size_t)n, sizeof(double), cmpd);
    double v = tmp[(size_t)(q * (double)(n - 1))];
    free(tmp);
    return v;
}

static void note(int c, long long dt) {
    atomic_fetch_add(&cnt[c], 1ULL);
    atomic_fetch_add(&tot[c], (unsigned long long)dt);
    if (!samples[c]) {
        pthread_mutex_lock(&samp_lock);
        if (!samples[c]) samples[c] = malloc(sizeof(double) * GFX906_HIP_TRACE_CAP);
        pthread_mutex_unlock(&samp_lock);
    }
    if (samples[c]) {
        unsigned long long i = atomic_fetch_add(&nsamp[c], 1ULL);
        if (i < GFX906_HIP_TRACE_CAP) samples[c][i] = (double)dt;
    }
    unsigned long long p = atomic_load(&mx[c]);
    while ((unsigned long long)dt > p &&
           !atomic_compare_exchange_weak(&mx[c], &p, (unsigned long long)dt)) {}
}
static pthread_mutex_t dump_lock = PTHREAD_MUTEX_INITIALIZER;
static long report_every_sec = 0;
static void dump(const char *why);

/* vLLM teardown does not guarantee a clean exit, and a tracer whose numbers only appear
 * in an atexit handler loses the whole run exactly when the run went wrong. So the shim
 * also dumps on a timer from its own thread. */
static void *ticker(void *arg) {
    (void)arg;
    long sec = report_every_sec > 0 ? report_every_sec : 30;
    for (;;) {
        sleep((unsigned)sec);
        dump("tick");
    }
    return NULL;
}

static void dump(const char *why) {
    pthread_mutex_lock(&dump_lock);
    if (!out) { pthread_mutex_unlock(&dump_lock); return; }
    {
        char ts[40]; struct timespec t; clock_gettime(CLOCK_REALTIME, &t);
        struct tm tmv; localtime_r(&t.tv_sec, &tmv);
        strftime(ts, sizeof(ts), "%H:%M:%S", &tmv);
        fprintf(out, "[hip-trace] %s at %s\n", why, ts);
    }
    for (int i = 0; i < CAT_N; ++i) {
        unsigned long long c = atomic_load(&cnt[i]);
        if (!c) continue;
        unsigned long long t = atomic_load(&tot[i]);
        unsigned long long s = atomic_load(&nsamp[i]);
        fprintf(out,
                "  %-13s n=%-9llu total=%9.1f ms mean=%8.2f us "
                "p50=%8.2f us p90=%9.2f us p99=%9.2f us max=%9.2f us%s\n",
                CATNAMES[i], c, t / 1e6, (double)t / (double)c / 1e3,
                pct(i, 0.50) / 1e3, pct(i, 0.90) / 1e3, pct(i, 0.99) / 1e3,
                atomic_load(&mx[i]) / 1e3,
                s > GFX906_HIP_TRACE_CAP ? " (percentiles from first 100k calls)" : "");
    }
    if (census_on) dump_census();
    fflush(out);
    pthread_mutex_unlock(&dump_lock);
}
static void init(void);
__attribute__((destructor)) static void fini(void) { dump("final"); }
/* Open the file when the library loads, not on first HIP call: if a rank dies before any
 * HIP call, its trace file still exists and says so, instead of being silently absent --
 * and it makes %p substitution testable without a GPU. */
__attribute__((constructor)) static void boot(void) { init(); }
static void init(void) {
    if (inited) return;
    inited = 1;
    const char *e = getenv("GFX906_HIP_TRACE_EVERY");
    report_every = e ? atoll(e) : 0;
    const char *p = getenv("GFX906_HIP_TRACE_FILE");
    if (p && *p) {
        /* %p -> pid. A TP8 boot has eight worker ranks all inheriting the same env, and a
         * single path would have them truncating each other's traces (mode is "w"). */
        char path[4096];
        const char *at = strstr(p, "%p");
        if (at) {
            size_t pre = (size_t)(at - p);
            if (pre > sizeof(path) - 32) pre = sizeof(path) - 32;
            memcpy(path, p, pre);
            snprintf(path + pre, sizeof(path) - pre, "%d%s", (int)getpid(), at + 2);
        } else {
            snprintf(path, sizeof(path), "%s", p);
        }
        out = fopen(path, "w");
        if (out) {
            fprintf(out, "# hip-trace pid=%d path=%s\n", (int)getpid(), path);
            fflush(out);
        }
    }
    const char *cz = getenv("GFX906_HIP_TRACE_CENSUS");
    census_on = cz && cz[0] == '1';
    const char *es = getenv("GFX906_HIP_TRACE_EVERYSEC");
    report_every_sec = es ? atol(es) : 30;
    if (report_every_sec > 0 && out) {
        pthread_t th;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        pthread_create(&th, &at, ticker, NULL);
        pthread_attr_destroy(&at);
    }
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
    census(f);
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
    census(f);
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
    census(f);
    hipError_t rc = real_exlaunchc(cfg, f, args);
    note(CAT_LAUNCH, now_ns() - t0);
    after_launch();
    return rc;
}
