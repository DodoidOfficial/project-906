/*
 * Symbols newer than Debian's RCCL (7.2.4) that a gfx906 PyTorch build
 * (linked against ROCm 7.14 RCCL) hard-links:
 *
 *   ncclCommMemStats ncclCommResume ncclCommSuspend ncclCommDump
 *   ncclPutSignal ncclSignal ncclWaitSignal
 *
 * Without them `import torch` dies with
 *   ImportError: libtorch_hip.so: undefined symbol: ncclCommResume
 *
 * All of these are torch-side features vLLM never calls (comm suspend/resume,
 * device-memory stats, debug dump, and the stream-message signal/wait API).
 * Each stub returns ncclInvalidUsage (5) so a caller that does reach one gets
 * a clean "not supported here" instead of a silent success. The collectives
 * themselves (AllReduce/Send/Recv/...) keep coming from Debian's librccl.so.1.
 *
 * Build + install:
 *   g++ -O2 -fPIC -shared -Wl,-soname,libgfx906-nccl-shim.so \
 *       -o libgfx906-nccl-shim.so nccl_shim.cc
 *   install -Dm755 libgfx906-nccl-shim.so /usr/local/lib/ && ldconfig
 *
 * Load it before torch (RTLD_GLOBAL), e.g. via LD_PRELOAD=/usr/local/lib/
 * libgfx906-nccl-shim.so, or a site-packages .pth that ctypes-loads it.
 */

#include <string>
#include <unordered_map>

namespace
{
constexpr int NCCL_INVALID_USAGE = 5;
}

struct ncclComm;

extern "C" int
ncclCommResume(ncclComm*)
{
    return NCCL_INVALID_USAGE;
}

extern "C" int
ncclCommSuspend(ncclComm*, int)
{
    return NCCL_INVALID_USAGE;
}

extern "C" int
ncclCommMemStats(ncclComm*, int, unsigned long long*)
{
    return NCCL_INVALID_USAGE;
}

extern "C" int
ncclSignal(ncclComm*, void*)
{
    return NCCL_INVALID_USAGE;
}

extern "C" int
ncclWaitSignal(ncclComm*, int, void*)
{
    return NCCL_INVALID_USAGE;
}

extern "C" int
ncclPutSignal(ncclComm*, int, void*, void*, void*)
{
    return NCCL_INVALID_USAGE;
}

int
ncclCommDump(ncclComm*, std::unordered_map<std::string, std::string>&)
{
    return NCCL_INVALID_USAGE;
}
