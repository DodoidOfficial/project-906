# Environment for building and serving the gfx906 fork against Debian's ROCm
# packages (prefix /usr, no /opt/rocm) with the community gfx906 PyTorch stack.
# Source from the repository root (or anywhere):
#   source tools/gfx906_debian/env.sh
#
# The defaults below target Debian forky/sid with LLVM/Clang 21 and ROCm 7.2.4
# packages from experimental. Override the GFX906_* variables if your Debian
# install uses a different LLVM version or library directory.

_GFX906_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export GFX906_REPO_ROOT=$(cd "$_GFX906_HERE/../.." && pwd)
unset _GFX906_HERE

export GFX906_LLVM_BIN=${GFX906_LLVM_BIN:-/usr/lib/llvm-21/bin}
export GFX906_LIBDIR=${GFX906_LIBDIR:-/usr/lib/x86_64-linux-gnu}
export GFX906_SHIM_DIR=${GFX906_SHIM_DIR:-/usr/local/lib}
export GFX906_RCCL_PREFIX=${GFX906_RCCL_PREFIX:-$HOME/local/rccl-gfx906}

export PATH="$HOME/.local/bin:$GFX906_REPO_ROOT/.venv/bin:$PATH"

# Debian ROCm layout (no /opt/rocm).
export ROCM_PATH=/usr
export HIP_PATH=/usr
export HIPCXX="$GFX906_LLVM_BIN/clang"
export HIP_CLANG_PATH="$GFX906_LLVM_BIN"
export PYTORCH_ROCM_ARCH=gfx906
export VLLM_GFX906_HIP_LIB_PATH="$GFX906_LIBDIR/libamdhip64.so.7"

export LD_LIBRARY_PATH="$GFX906_LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ -f "$GFX906_RCCL_PREFIX/lib/librccl.so.1" ]; then
  export LD_LIBRARY_PATH="$GFX906_RCCL_PREFIX/lib:$LD_LIBRARY_PATH"
fi

# The gfx906 PyTorch build links NCCL symbols newer than Debian's librccl.
if [ -f "$GFX906_SHIM_DIR/libgfx906-nccl-shim.so" ]; then
  export LD_PRELOAD="$GFX906_SHIM_DIR/libgfx906-nccl-shim.so${LD_PRELOAD:+:$LD_PRELOAD}"
fi

# The gfx906 flash-attention package is Triton-only (no C extension).
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE

export MAX_JOBS=${MAX_JOBS:-12}
export CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE:-Release}
