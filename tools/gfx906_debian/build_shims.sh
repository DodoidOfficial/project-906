#!/usr/bin/env bash
# Build the two small host shims needed by a gfx906 PyTorch build on Debian's
# ROCm packages:
#   - librocprofiler-sdk.so.1: no-op provider required by libtorch_cpu.so
#   - libgfx906-nccl-shim.so: newer NCCL entry points missing from Debian RCCL
#
# Usage:
#   tools/gfx906_debian/build_shims.sh [OUT_DIR] [INSTALL_LIBDIR]
# Default OUT_DIR is tools/gfx906_debian/build; if INSTALL_LIBDIR is given the
# libraries are installed there (sudo is used when needed, e.g. /usr/local/lib).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:-"$HERE/build"}
INSTALL_DIR=${2:-}

mkdir -p "$OUT"
cc -O2 -fPIC -shared -Wall \
  -Wl,-soname,librocprofiler-sdk.so.1 \
  -o "$OUT/librocprofiler-sdk.so.1.0.0" \
  "$HERE/shims/rocprofiler_sdk_stub.c"
ln -sfn librocprofiler-sdk.so.1.0.0 "$OUT/librocprofiler-sdk.so.1"

c++ -O2 -fPIC -shared -Wall \
  -Wl,-soname,libgfx906-nccl-shim.so \
  -o "$OUT/libgfx906-nccl-shim.so" \
  "$HERE/shims/nccl_shim.cc"

if [ -n "$INSTALL_DIR" ]; then
  SUDO=""
  if [ ! -w "$INSTALL_DIR" ] && [ "$(id -u)" -ne 0 ]; then SUDO=sudo; fi
  $SUDO install -d "$INSTALL_DIR"
  $SUDO install -m 644 "$OUT/librocprofiler-sdk.so.1.0.0" "$INSTALL_DIR/"
  $SUDO ln -sfn librocprofiler-sdk.so.1.0.0 "$INSTALL_DIR/librocprofiler-sdk.so.1"
  $SUDO install -m 755 "$OUT/libgfx906-nccl-shim.so" "$INSTALL_DIR/"
  if command -v ldconfig >/dev/null 2>&1; then $SUDO ldconfig; fi
  echo "Installed shims into $INSTALL_DIR"
else
  echo "Built shims in $OUT"
  echo "Install with: sudo install -m 644 $OUT/librocprofiler-sdk.so.1.0.0 /usr/local/lib/"
  echo "              sudo ln -sf librocprofiler-sdk.so.1.0.0 /usr/local/lib/librocprofiler-sdk.so.1"
  echo "              sudo install -m 755 $OUT/libgfx906-nccl-shim.so /usr/local/lib/"
  echo "              sudo ldconfig"
fi
