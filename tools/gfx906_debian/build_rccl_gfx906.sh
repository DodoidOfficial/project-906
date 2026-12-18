#!/usr/bin/env bash
# Build RCCL with gfx906 device code against Debian's ROCm packages.
#
# Debian's librccl1 (7.2.4) ships no usable gfx906 device code, so the first
# collective fails (hipErrorInvalidKernelFile / segfault in hipExtLaunchKernel).
# Upstream ROCm/RCCL supports gfx906; this script builds the rocm-7.2.4 tag
# from source and installs it into $HOME/local/rccl-gfx906 (override PREFIX).
#
# Requirements:
#   - Debian ROCm packages from tools/gfx906_debian/bootstrap_debian.sh
#   - Active swap/headroom: the device-code link peaks around 9-12 GiB RSS and
#     takes roughly 20-30 minutes; the memory guard kills lld below 2.5 GiB
#     free RAM+swap.
#   - ROCM_SMI_SHIM: directory containing the legacy rocm_smi headers/library
#     (include/rocm_smi/rocm_smi.h and lib/librocm_smi64.so). Debian ships the
#     newer amd_smi API only; extract the legacy files from an AMD ROCm 7.x
#     image/SDK, e.g.:
#       mkdir -p ~/local/rocm-smi-shim/include
#       docker run --rm -v "$HOME/local/rocm-smi-shim:/out" --entrypoint bash \
#         <rocm-image> -c 'cp -a /opt/rocm/include/rocm_smi /out/include/'
#     RCCL only uses SMI when NCCL_USE_ROCM_SMI_LIB=1; this is build-time only.
#
# Usage:
#   tools/gfx906_debian/build_rccl_gfx906.sh
# Env overrides: SRC, TAG, PREFIX, JOBS, ARCH, ROCM_PREFIX, ROCM_SMI_SHIM,
#                ROCM_VERSION.
set -euo pipefail

SRC=${SRC:-$HOME/.local/rccl-src}
TAG=${TAG:-rocm-7.2.4}
PREFIX=${PREFIX:-$HOME/local/rccl-gfx906}
ROCM_PREFIX=${ROCM_PREFIX:-$HOME/rocm-debian}
ROCM_SMI_SHIM=${ROCM_SMI_SHIM:-$HOME/local/rocm-smi-shim}
ROCM_VERSION=${ROCM_VERSION:-7.2.4}
JOBS=${JOBS:-24}
ARCH=${ARCH:-gfx906}
LLVM_BIN=${GFX906_LLVM_BIN:-/usr/lib/llvm-21/bin}

if ! swapon --show=NAME --noheadings 2>/dev/null | grep -q .; then
  echo "ERROR: no active swap; the RCCL device-code link needs ~12 GiB headroom." >&2
  echo "       Enable swap or free enough RAM before building." >&2
  exit 1
fi

if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 --branch "$TAG" https://github.com/ROCm/RCCL.git "$SRC"
fi

sudo apt-get install -y --no-install-recommends \
  rocm-cmake librocm-core-dev librocm-core1 libhsa-runtime-dev \
  libhsakmt1 libdrm-dev libsqlite3-dev libfmt-dev hipcc clang-21 || true

if [ ! -f "$ROCM_SMI_SHIM/include/rocm_smi/rocm_smi.h" ]; then
  echo "ERROR: missing $ROCM_SMI_SHIM/include/rocm_smi/rocm_smi.h" >&2
  echo "       Extract legacy rocm_smi headers/lib from a ROCm 7.x image or SDK" >&2
  echo "       and set ROCM_SMI_SHIM to that directory (see script header)." >&2
  exit 1
fi

cd "$SRC"
ROCM_PATH="$ROCM_PREFIX" CC=/usr/bin/cc CXX="$LLVM_BIN/clang++" \
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGPU_TARGETS="$ARCH" -DAMDGPU_TARGETS="$ARCH" \
  -DBUILD_TESTING=OFF \
  -DEXPLICIT_ROCM_VERSION="$ROCM_VERSION" \
  -DRCCL_ROCPROFILER_REGISTER=OFF \
  -DCMAKE_PREFIX_PATH="$ROCM_PREFIX;$ROCM_SMI_SHIM"

make -C build -j "$JOBS" > /tmp/rccl_build.log 2>&1 &
BUILD_PID=$!
while kill -0 "$BUILD_PID" 2>/dev/null; do
  if pgrep -x lld >/dev/null; then
    AV=$(( $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) \
          + $(awk '/SwapFree/{print int($2/1024)}' /proc/meminfo) ))
    if [ "$AV" -lt 2500 ]; then
      echo "memory guard: ${AV}MB free (mem+swap) -> killing lld, aborting build" >&2
      pkill -x lld; kill "$BUILD_PID" 2>/dev/null || true; exit 1
    fi
  fi
  sleep 10
done
if grep -q "error:" /tmp/rccl_build.log; then
  tail -40 /tmp/rccl_build.log; exit 1
fi

mkdir -p "$PREFIX/lib"
cp -a build/librccl.so.1.0 "$PREFIX/lib/"
ln -sfn librccl.so.1.0 "$PREFIX/lib/librccl.so.1"
ln -sfn librccl.so.1.0 "$PREFIX/lib/librccl.so"
echo
echo "Installed $PREFIX/lib/librccl.so.1"
echo "Source tools/gfx906_debian/env.sh to prepend $PREFIX/lib to LD_LIBRARY_PATH."
