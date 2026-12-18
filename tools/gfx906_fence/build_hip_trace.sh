#!/usr/bin/env bash
# Build the HIP-API host-time tracer (LD_PRELOAD). No profiler, no rocprofiler, no privilege.
#
# WHY: kernel-level GPU tracing is unavailable through rocprofiler-sdk on this box (it collects
# zero records -- see docs/gfx906/glm53-flash.md), and the step timer can
# only report "the step took N ms of host time", which is the number that misled us. This shim
# says WHERE that host time goes: launches, graph launches, syncs, memcpys.
#
# ALWAYS run tools/gfx906_fence/test_hip_trace.py after changing this file. An unbound symbol
# reports nothing, so an undercount is indistinguishable from a cheap workload -- and the first
# version of this tool undercounted 13x without noticing.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=${OUT:-$HERE/libgfx906_hip_trace.so}
gcc -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/usr/include/hip \
    -Wl,--version-script="$HERE/hip_trace.map" -o "$OUT" "$HERE/hip_trace.c" -ldl
echo "built $OUT"
echo "gate:  python3 $HERE/test_hip_trace.py --gpu <gpu>"
echo "use:   LD_PRELOAD=$OUT GFX906_HIP_TRACE_EVERY=2000 GFX906_HIP_TRACE_FILE=/tmp/hip.txt <cmd>"
