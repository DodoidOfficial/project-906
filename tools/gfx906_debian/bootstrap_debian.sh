#!/usr/bin/env bash
# Bootstrap a Debian-native gfx906 vLLM development environment (no Docker,
# no /opt/rocm). This records the setup validated on Debian forky/sid with
# Debian's ROCm 7.2.4 packages from experimental and a community gfx906
# PyTorch build. Review the commands before running them on another host.
#
# Usage:
#   tools/gfx906_debian/bootstrap_debian.sh
# Then:
#   source tools/gfx906_debian/env.sh
#   tools/gfx906_debian/build_rccl_gfx906.sh   # required for TP > 1
#
# Environment overrides:
#   REPO            repository root (default: script's ../..)
#   TORCH_SRC_IMG   Docker image holding the gfx906 torch/triton/flash_attn
#                   stack (default: unverbraucht/vllm-gfx906:0.31.0-rocm-7.14)
#   TORCH_PKGS      cache directory for the copied Python packages
#   ROCM_PREFIX     /opt/rocm-shaped CMake prefix (default: $HOME/rocm-debian)
#   LLVM_BIN        versioned LLVM toolchain dir (default: /usr/lib/llvm-21/bin)
#   VLLM_VERSION_OVERRIDE  version string for editable install (default 0.31.0)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd "$HERE/../.." && pwd)}
TORCH_SRC_IMG=${TORCH_SRC_IMG:-unverbraucht/vllm-gfx906:0.31.0-rocm-7.14}
TORCH_PKGS=${TORCH_PKGS:-$HOME/gfx906-pkgs}
ROCM_PREFIX=${ROCM_PREFIX:-$HOME/rocm-debian}
LLVM_BIN=${LLVM_BIN:-/usr/lib/llvm-21/bin}
LLVM_ROOT=$(dirname "$LLVM_BIN")
MULTIARCH=$(dpkg-architecture -qDEB_HOST_MULTIARCH 2>/dev/null || echo x86_64-linux-gnu)
LIBDIR=${GFX906_LIBDIR:-/usr/lib/$MULTIARCH}
SHIM_DIR=${GFX906_SHIM_DIR:-/usr/local/lib}
VLLM_VERSION_OVERRIDE=${VLLM_VERSION_OVERRIDE:-0.31.0}

if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; fi

if ! grep -Rqs '^deb .*experimental' /etc/apt/sources.list /etc/apt/sources.list.d/ 2>/dev/null; then
  echo "ERROR: Debian experimental repository is not enabled." >&2
  echo "Add a line such as:" >&2
  echo "  deb http://deb.debian.org/debian experimental main contrib non-free" >&2
  echo "then rerun this script." >&2
  exit 1
fi

echo "== Installing Debian ROCm packages =="
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  build-essential gcc g++ git cmake ninja-build ccache curl rsync \
  python3-venv python3-numba python3-numpy pkg-config \
  hipcc hipify-perl rocm-cmake rocm-core rocminfo rocm-smi \
  clang-21 llvm-21 llvm-21-dev rocm-device-libs-21 \
  libamdhip64-dev libhiprtc7 libamd-comgr-dev \
  libhsa-runtime-dev libhsa-runtime64-1 libhsakmt1 \
  libnuma-dev libdrm-dev libsqlite3-dev libfmt-dev \
  libboost-atomic1.92.0
$SUDO apt-get install -y --no-install-recommends -t experimental \
  libhipblas3 libhipblas-dev libhipblaslt1 libhipblaslt-dev \
  librocblas5 librocblas-dev libhipfft0 libhipfft-dev \
  libhiprand1 libhiprand-dev libhipsolver1 libhipsparse4 \
  libhipsparselt0 librocrand1 librocrand-dev librocprim-dev \
  librocthrust-dev libroctx64-4 librocfft0 \
  librccl1 librccl-dev librocm-core1 librocm-core-dev \
  libamd-smi-dev libhsa-amd-aqlprofile64-1 \
  libhsa-amd-aqlprofile64-1-dev librocprofiler-register-0 \
  librocprofiler-register-0-dev

echo "== Installing MIOpen runtime with Boost 1.90 shim =="
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cd "$TMP"
apt-get download -t experimental libmiopen1
dpkg -x libmiopen1_*_amd64.deb "$TMP/mio"
MIO_SO=$(find "$TMP/mio" -name 'libMIOpen.so.1.0' | head -1)
if [ -n "$MIO_SO" ]; then
  $SUDO install -m 644 "$MIO_SO" "$LIBDIR/libMIOpen.so.1.0"
  $SUDO ln -sfn libMIOpen.so.1.0 "$LIBDIR/libMIOpen.so.1"
fi
if [ -e "$LIBDIR/libboost_atomic.so.1.92.0" ]; then
  $SUDO ln -sfn "$LIBDIR/libboost_atomic.so.1.92.0" \
               "$SHIM_DIR/libboost_atomic.so.1.90.0"
fi
$SUDO ldconfig

echo "== Building host shims =="
"$HERE/build_shims.sh" "$TMP/shim-build" "$SHIM_DIR"

echo "== Creating /opt/rocm-shaped CMake prefix at $ROCM_PREFIX =="
rm -rf "$ROCM_PREFIX"
mkdir -p "$ROCM_PREFIX/lib/cmake/rocm_smi" "$ROCM_PREFIX/include" \
         "$ROCM_PREFIX/bin" "$ROCM_PREFIX/amdgcn"
ln -sfn "$LLVM_ROOT" "$ROCM_PREFIX/lib/llvm"
ln -sfn "$LLVM_ROOT/lib/clang/21/amdgcn/bitcode" "$ROCM_PREFIX/amdgcn/bitcode"
ln -sfn /usr/include "$ROCM_PREFIX/include"
ln -sfn /usr/bin "$ROCM_PREFIX/bin"
for so in libamdhip64 libhipblas libhipblaslt librocblas libhiprtc \
          libhiprtc-builtins libroctx64; do
  [ -e "$LIBDIR/$so.so" ] && ln -sfn "$LIBDIR/$so.so" "$ROCM_PREFIX/lib/$so.so"
done
[ -e "$LIBDIR/libamd_smi.so" ] && \
  ln -sfn "$LIBDIR/libamd_smi.so" "$ROCM_PREFIX/lib/libamd_smi.so"
[ -e "$LIBDIR/libamd_smi.so" ] && \
  ln -sfn "$LIBDIR/libamd_smi.so" "$ROCM_PREFIX/lib/librocm_smi64.so"
cat > "$ROCM_PREFIX/lib/cmake/rocm_smi/rocm_smi-config.cmake" <<CMAKE
# Minimal bridge: PyTorch expects find_package(rocm_smi) and target rocm_smi64.
if(NOT TARGET rocm_smi64)
  add_library(rocm_smi64 SHARED IMPORTED)
  set_target_properties(rocm_smi64 PROPERTIES
    IMPORTED_LOCATION "$LIBDIR/libamd_smi.so"
    INTERFACE_INCLUDE_DIRECTORIES "/usr/include")
endif()
set(rocm_smi_FOUND TRUE)
CMAKE

echo "== Creating .venv and installing gfx906 PyTorch stack =="
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -f "$HOME/.local/bin/env" ] && . "$HOME/.local/bin/env"
cd "$REPO"
[ -d .venv ] || uv venv --python 3.12
uv pip install --python .venv/bin/python "setuptools>=77" "packaging>=24.2" wheel pip

if [ ! -d "$TORCH_PKGS/torch" ]; then
  mkdir -p "$TORCH_PKGS"
  docker run --rm --entrypoint bash -v "$TORCH_PKGS":/out "$TORCH_SRC_IMG" -c \
    'cd /usr/local/lib/python3.12/dist-packages && cp -a torch torchvision torchaudio triton flash_attn* amdsmi torchgen functorch* torch_c_dlpack_ext torch-*.dist-info torchvision-*.dist-info torchaudio-*.dist-info triton-*.dist-info flash_attn-*.dist-info amdsmi-*.dist-info torchgen-*.dist-info torch_c_dlpack_ext-*.dist-info /out/ 2>/dev/null || true'
fi
cp -a "$TORCH_PKGS"/* .venv/lib/python3.12/site-packages/
.venv/bin/python - <<'PY'
import glob, pathlib
for di in glob.glob('.venv/lib/python3.12/site-packages/*.dist-info'):
    p = pathlib.Path(di, 'RECORD')
    if not p.exists():
        p.touch()
PY

echo "== Installing Python dependencies =="
uv pip install --python .venv/bin/python --no-deps \
  regex "safetensors>=0.6.2,<0.8.0" "torchao==0.17.0" "llguidance==1.3.0" \
  outlines_core==0.2.14 diskcache "xgrammar==0.2.1" "transformers==5.12.1" \
  "tokenizers>=0.21.1" "sentencepiece>=0.2.0" "protobuf<7,>=5.28" \
  "fastsafetensors>=0.3.3" "runai-model-streamer[s3,gcs,azure]==0.15.7" \
  "tensorizer==2.10.1" "compressed-tensors" "tilelang==0.1.10" \
  "conch-triton-kernels==1.2.1" || true
uv pip install --python .venv/bin/python \
  "setuptools>=78.1.1,<80.0.0" "setuptools-scm>=8" "setuptools-rust>=1.9.0" \
  "numpy>=2.0" "einops" "msgspec" "cloudpickle" "watchdog" "python-json-logger" \
  "ninja" "pyyaml>=5.4" "six" "regex" "depyf==0.20.0" "protobuf" \
  "aiohttp" "openai==2.37.0" "pydantic" "prometheus_client" \
  "prometheus-fastapi-instrumentator" "partial_json_parser" "blake3" \
  "lark==1.2.2" "ijson" "watchfiles" "jinja2" "setproctitle" "pytest>=6.0" \
  "httpx<1.0" "aenum" "nvidia-ml-py" "fastapi" "filelock>=3.16.1" "cbor2" \
  "model-hosting-container-standards<1.0.0,>=0.1.14" "mcp" \
  "opentelemetry-sdk" "opentelemetry-exporter-otlp" "opentelemetry-api" \
  "opentelemetry-exporter-prometheus" \
  "opentelemetry-semantic-conventions-ai>=0.4.1" "gguf>=0.17" \
  "jsonschema" "psutil" "tblib" || true
if ! .venv/bin/python -c "import numba" 2>/dev/null; then
  SP=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  D=/usr/lib/python3/dist-packages
  for mod in numba llvmlite; do
    [ -e "$D/$mod" ] && ln -sfn "$D/$mod" "$SP/$mod"
  done
  for di in "$D"/numba-*.dist-info "$D"/llvmlite-*.dist-info; do
    [ -e "$di" ] && ln -sfn "$di" "$SP/"
  done
fi

echo "== Installing editable package and building extensions =="
# Load the same environment a user will source at runtime, then override
# ROCM_PATH only for the build (CMake needs the /opt/rocm-shaped prefix).
# shellcheck disable=SC1091
source "$HERE/env.sh"
unset CMAKE_HIP_ARCHITECTURES
export FETCHCONTENT_BASE_DIR=${FETCHCONTENT_BASE_DIR:-/tmp/vllm-deps}
export VLLM_VERSION_OVERRIDE
uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
ROCM_PATH="$ROCM_PREFIX" .venv/bin/python setup.py build_ext --inplace -j "${MAX_JOBS:-8}"

cp "$REPO/docs/gfx906/gfx906-blocking-sync.pth" \
   .venv/lib/python3.12/site-packages/gfx906-blocking-sync.pth
printf '%s\n' "$LIBDIR/libamdhip64.so.7" > \
   .venv/lib/python3.12/site-packages/_vllm_gfx906_hip_lib_path.pth

echo
echo "Bootstrap complete. Next:"
echo "  source tools/gfx906_debian/env.sh"
echo "  tools/gfx906_debian/build_rccl_gfx906.sh   # for TP > 1 (needs swap + rocm_smi headers)"
