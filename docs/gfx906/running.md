# Running & building the gfx906 fork (Debian-native, 8× MI50/MI60)

This is the tested recipe for the current 8× MI50/MI60 (`gfx906`) development
and GLM-5.3-Flash serving configuration. Most gfx906 vLLM documentation assumes
AMD's ROCm installed under `/opt/rocm` (often built from source or modified for
gfx906). On Debian, ROCm is packaged under `/usr` and a few host bridges are
needed to use a community gfx906 PyTorch build with it. This page describes
that setup and the serving configuration used for the fork.

The helper scripts referenced below live in the repository under
[`tools/gfx906_debian/`](../../tools/gfx906_debian/):

- `env.sh` — environment exports for building/running
- `bootstrap_debian.sh` — package/shims/venv/build bootstrap (review before running)
- `build_shims.sh` and `shims/` — sources and build for the two host shims
- `build_rccl_gfx906.sh` — source build of RCCL for gfx906 (needed for TP > 1)

Verified 2026-12-18 on `glm53-moe-m1-zeros` with the recommended GLM-5.3-Flash
command below: cold boot from a stopped service reached `/v1/models` and
`/health` in about 256 s; the log reported
`GPU KV cache size: 3,663,489 tokens, Maximum concurrency for 1,048,576 tokens per request: 3.49x`;
`qrep` was active from its default (`dcp_q_replicate=True`, `ag_rs`, no
`VLLM_DCP_Q_REPLICATE` env set); and a short `/v1/completions` request returned
`' Paris. ...'`.

## Tested environment

| Component | Version / location |
|---|---|
| Host | Debian GNU/Linux `forky/sid`; 8× AMD Instinct MI60/MI50 (`gfx906`), 32 GiB each |
| ROCm userspace | Debian packages: HIP runtime `libamdhip64-7 7.2.4-1~exp1`, `hipcc 7.0.2+dfsg-4`, LLVM/Clang `21.1.8`, rocBLAS/hipBLAS/hipBLASLt/rocFFT/hipFFT/hipRAND/rocRAND/hipSPARSE/hipSOLVER/hipSPARSELt `7.2.4`, HSA runtime `7.2.4`, `rocm-device-libs-21`; prefix `/usr` |
| PyTorch stack | `torch 2.13.0+gfx906` (`torch.version.hip == 7.14.60850`), `triton 3.8.0`, `flash_attn 2.8.3` (Triton-only), `amdsmi 26.5.0`, from a community gfx906 ROCm 7.14 image (`unverbraucht/vllm-gfx906:0.31.0-rocm-7.14` was used for testing; set `TORCH_SRC_IMG` to use another image with the same Python package layout) |
| Python | `3.12` in a repo-local `.venv` |
| vLLM | editable install, extensions built in-tree |
| Local RCCL | upstream `ROCm/RCCL` tag `rocm-7.2.4` built for `gfx906` (see below; required for TP > 1) |

Debian's own `python3-torch` is CPU-only. The gfx906 `torch`/`triton`/`flash_attn`
stack must come from a gfx906 ROCm 7.14 build; do not replace it with Debian's
Python torch package.

## Debian ROCm packages

Enable Debian `experimental` alongside `forky` (for example, add
`deb http://deb.debian.org/debian experimental main contrib non-free` to apt
sources), then install the ROCm stack. The math/comm libraries below are the
`7.2.4` experimental line that matches `libamdhip64.so.7`:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  build-essential gcc g++ git cmake ninja-build ccache curl rsync \
  python3-venv python3-numba python3-numpy pkg-config \
  hipcc hipify-perl rocm-cmake rocm-core rocminfo rocm-smi \
  clang-21 llvm-21 llvm-21-dev rocm-device-libs-21 \
  libamdhip64-dev libhiprtc7 libamd-comgr-dev \
  libhsa-runtime-dev libhsa-runtime64-1 libhsakmt1 \
  libnuma-dev libdrm-dev libsqlite3-dev libfmt-dev \
  libboost-atomic1.92.0

sudo apt-get install -y --no-install-recommends -t experimental \
  libhipblas3 libhipblas-dev libhipblaslt1 libhipblaslt-dev \
  librocblas5 librocblas-dev libhipfft0 libhipfft-dev \
  libhiprand1 libhiprand-dev libhipsolver1 libhipsparse4 \
  libhipsparselt0 librocrand1 librocrand-dev librocprim-dev \
  librocthrust-dev libroctx64-4 librocfft0 \
  librccl1 librccl-dev librocm-core1 librocm-core-dev \
  libamd-smi-dev libhsa-amd-aqlprofile64-1 \
  libhsa-amd-aqlprofile64-1-dev librocprofiler-register-0 \
  librocprofiler-register-0-dev
```

`tools/gfx906_debian/bootstrap_debian.sh` performs these steps together with
the host bridges and venv setup below. Adjust package names if a later Debian
upload changes them; the package versions above are the tested set.

## Required Debian bridges

### 1. `/opt/rocm`-shaped CMake prefix (`$HOME/rocm-debian`)

PyTorch's/vLLM's CMake `FindHIP` expects `${ROCM_PATH}/lib/llvm` and
`${ROCM_PATH}/amdgcn/bitcode`, while Debian puts them under
`/usr/lib/llvm-21` and `/usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode`. Create a
symlink farm:

```bash
R=$HOME/rocm-debian
mkdir -p "$R/lib/cmake/rocm_smi" "$R/include" "$R/bin" "$R/amdgcn"
ln -sfn /usr/lib/llvm-21 "$R/lib/llvm"
ln -sfn /usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode "$R/amdgcn/bitcode"
ln -sfn /usr/include "$R/include"
ln -sfn /usr/bin "$R/bin"
for so in libamdhip64 libhipblas libhipblaslt librocblas libhiprtc \
          libhiprtc-builtins libroctx64; do
  ln -sfn "/usr/lib/x86_64-linux-gnu/$so.so" "$R/lib/$so.so"
done
# Map PyTorch's expected rocm_smi64 target onto Debian's libamd_smi:
ln -sfn /usr/lib/x86_64-linux-gnu/libamd_smi.so "$R/lib/libamd_smi.so"
ln -sfn /usr/lib/x86_64-linux-gnu/libamd_smi.so "$R/lib/librocm_smi64.so"
cat > "$R/lib/cmake/rocm_smi/rocm_smi-config.cmake" <<'CMAKE'
if(NOT TARGET rocm_smi64)
  add_library(rocm_smi64 SHARED IMPORTED)
  set_target_properties(rocm_smi64 PROPERTIES
    IMPORTED_LOCATION "/usr/lib/x86_64-linux-gnu/libamd_smi.so"
    INTERFACE_INCLUDE_DIRECTORIES "/usr/include")
endif()
set(rocm_smi_FOUND TRUE)
CMAKE
```

Use `$HOME/rocm-debian` (or another directory you choose) as the build-time
`ROCM_PATH`; it is not meant to be the runtime `ROCM_PATH`.

Debian's HIP is not under `/opt/rocm`. Do **not** set
`HSA_OVERRIDE_GFX_VERSION` on this stack — `gfx906` is native in LLVM 21 and
the Debian ROCm packages.

### 2. Host shims in `/usr/local/lib` (sources in `tools/gfx906_debian/shims/`)

Debian's ROCm packages are missing two things a gfx906 PyTorch build links
against. Build and install the shims with:

```bash
sudo tools/gfx906_debian/build_shims.sh /tmp/gfx906-shims /usr/local/lib
```

This compiles two small libraries from the checked-in sources:

- **`librocprofiler-sdk.so.1`** from
  `tools/gfx906_debian/shims/rocprofiler_sdk_stub.c`. Debian has no
  `rocprofiler-sdk` package (only `librocprofiler-register`), but
  `libtorch_cpu.so` has a hard `DT_NEEDED` on `librocprofiler-sdk.so.1` and
  imports 19 `rocprofiler_*` entry points, so `import torch` fails without a
  provider. The stub exports those entry points and returns
  `ROCPROFILER_STATUS_ERROR` ("unavailable") to PyTorch, and also implements
  `rocprofiler_set_api_table` so rocprofiler-register clients built with
  `RCCL_ROCPROFILER_REGISTER=ON` do not abort. Profiling stays disabled.
  Consequence: native `rocprofv3`/rocprofiler-sdk attribution does not work on
  this Debian stack (the Debian HSA/HIP runtime is not linked to
  rocprofiler-register, so even a source-built `rocprofv3` collects zero
  records). Use the in-tree step timer, host timer, skew logs, and
  CUDA-event/HIP-trace methods instead; see
  [`diagnostics.md`](diagnostics.md).
  The build command is also:
  `cc -O2 -fPIC -shared -Wall -Wl,-soname,librocprofiler-sdk.so.1 -o librocprofiler-sdk.so.1.0.0 tools/gfx906_debian/shims/rocprofiler_sdk_stub.c`,
  then install the file to `/usr/local/lib/` and point
  `librocprofiler-sdk.so.1` at it.
- **`libgfx906-nccl-shim.so`** from
  `tools/gfx906_debian/shims/nccl_shim.cc`. The gfx906 torch build links seven
  newer NCCL entry points removed from/absent in Debian's `librccl 7.2.4`:
  `ncclCommResume`, `ncclCommSuspend`, `ncclCommMemStats`, `ncclSignal`,
  `ncclWaitSignal`, `ncclPutSignal`, and C++ `ncclCommDump`. The shim returns
  `ncclInvalidUsage` for those torch-side calls; actual collectives still use
  Debian/locally built `librccl.so.1`. Preload it via `LD_PRELOAD` (the env
  script does this); without it, `import torch` fails with
  `undefined symbol: ncclCommResume`. Build command:
  `c++ -O2 -fPIC -shared -Wall -Wl,-soname,libgfx906-nccl-shim.so -o libgfx906-nccl-shim.so tools/gfx906_debian/shims/nccl_shim.cc`.

MIOpen is needed by the torch stack's `dlopen` fallback, but Debian's
experimental `libmiopen1` depends on `libboost-atomic1.90.0` while the current
suite ships Boost 1.92. Extract the MIOpen runtime from the `.deb` if apt
refuses the dependency, and provide the compatibility symlink:

```bash
cd /tmp && apt-get download -t experimental libmiopen1
dpkg -x libmiopen1_*_amd64.deb /tmp/mio
sudo install -m 644 "$(find /tmp/mio -name libMIOpen.so.1.0 | head -1)" \
     /usr/lib/x86_64-linux-gnu/
sudo ln -sfn libMIOpen.so.1.0 /usr/lib/x86_64-linux-gnu/libMIOpen.so.1
sudo ln -sfn /usr/lib/x86_64-linux-gnu/libboost_atomic.so.1.92.0 \
     /usr/local/lib/libboost_atomic.so.1.90.0
sudo ldconfig
```

### 3. Real gfx906 RCCL (required for TP > 1)

Debian's `librccl1 7.2.4-1~exp3` contains no usable `gfx906` device code: the
first collective fails (`hipFuncGetAttributes -> hipErrorInvalidKernelFile`,
then a segfault in `hipExtLaunchKernel`). Single-GPU runs work; TP=4 serving
does not. Upstream RCCL supports `gfx906`; build it from source with:

```bash
tools/gfx906_debian/build_rccl_gfx906.sh
```

Key points (details in the script header):

- Builds `ROCm/RCCL` tag `rocm-7.2.4` with `GPU_TARGETS=gfx906`,
  `EXPLICIT_ROCM_VERSION=7.2.4`, `RCCL_ROCPROFILER_REGISTER=OFF` (the no-op
  profiling stub would otherwise reject its API table).
- Needs legacy `rocm_smi` headers/library at `ROCM_SMI_SHIM`
  (default `~/local/rocm-smi-shim`): Debian ships only the newer `amd_smi`
  API. Extract `include/rocm_smi` (and `librocm_smi64.so` if required by your
  RCCL tree) from any AMD ROCm 7.x image/SDK; RCCL only calls into SMI when
  `NCCL_USE_ROCM_SMI_LIB=1`, so this is build-time only. The script header
  shows an example `docker run` from a ROCm image.
- The device-code link uses `lld` and peaks around 9–12 GiB RSS for 20–30 min.
  Ensure swap or equivalent headroom is available; the script refuses to link
  without swap and kills `lld` if free RAM+swap drops below 2.5 GiB.
- Output: `~/local/rccl-gfx906/lib/librccl.so.1` (override `PREFIX`). The env
  script prepends that directory to `LD_LIBRARY_PATH` when present; Debian's
  `/usr` copy is left untouched.

## Environment

Source the in-repo environment script:

```bash
source tools/gfx906_debian/env.sh
```

It exports (for the tested Debian/LLVM-21 layout; override `GFX906_*`
variables for other Debian releases):

```bash
export PATH="$HOME/.local/bin:$GFX906_REPO_ROOT/.venv/bin:$PATH"
export ROCM_PATH=/usr
export HIP_PATH=/usr
export HIPCXX=/usr/lib/llvm-21/bin/clang
export HIP_CLANG_PATH=/usr/lib/llvm-21/bin
export PYTORCH_ROCM_ARCH=gfx906
export VLLM_GFX906_HIP_LIB_PATH=/usr/lib/x86_64-linux-gnu/libamdhip64.so.7
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# plus ~/local/rccl-gfx906/lib when built
export LD_PRELOAD="/usr/local/lib/libgfx906-nccl-shim.so${LD_PRELOAD:+:$LD_PRELOAD}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export MAX_JOBS=${MAX_JOBS:-12}
export CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE:-Release}
```

Notes:

- `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` must be the bare word `TRUE`, not
  `"TRUE"` (literal quotes fail the strict checks in `vllm/platforms/rocm.py`
  and the gfx906 flash-attention shim). The gfx906 `flash_attn` package is
  Triton-only.
- Do not export `ROCM_PATH=$HOME/rocm-debian` in a serving shell; keep that
  override only on the build command. Runtime `ROCM_PATH=/usr` keeps
  `rocm-smi`/`hipconfig` resolving normally.
- `docs/gfx906/gfx906-blocking-sync.pth` is installed into the venv's
  `site-packages/` and flips HIP's device flags to blocking sync before torch
  initialises; without it TP workers can spin-wait on the host. Re-copy it
  after recreating the venv.
- `VLLM_GFX906_HIP_LIB_PATH` points at the real Debian `libamdhip64.so.7` so
  the early HIP shim can find it before ordinary library resolution.

## Python environment

`tools/gfx906_debian/bootstrap_debian.sh` automates the steps below (and the
Debian package/shims sections above). The essential manual steps are:

```bash
cd /path/to/vllm-gfx906-mobydick
uv venv --python 3.12 .venv
```

Install the gfx906 PyTorch stack from a gfx906 ROCm 7.14 image, not Debian's
CPU torch. The tested image is
`unverbraucht/vllm-gfx906:0.31.0-rocm-7.14`; set `TORCH_SRC_IMG` to use
another image with the same `/usr/local/lib/python3.12/dist-packages` layout:

```bash
mkdir -p ~/gfx906-pkgs
docker run --rm --entrypoint bash \
  -v ~/gfx906-pkgs:/out \
  unverbraucht/vllm-gfx906:0.31.0-rocm-7.14 -c \
  'cd /usr/local/lib/python3.12/dist-packages && cp -a torch torchvision torchaudio triton flash_attn* amdsmi torchgen functorch* torch_c_dlpack_ext torch-*.dist-info torchvision-*.dist-info torchaudio-*.dist-info triton-*.dist-info flash_attn-*.dist-info amdsmi-*.dist-info torchgen-*.dist-info torch_c_dlpack_ext-*.dist-info /out/ 2>/dev/null || true'
cp -a ~/gfx906-pkgs/* .venv/lib/python3.12/site-packages/
```

Install the Python runtime dependencies (the package list used to bootstrap
this host is in `bootstrap_debian.sh`), symlink Debian's system
`numba`/`llvmlite` if pip cannot build numba for Python 3.12 on this stack,
then make the editable install and install the test dependency `tblib`
(already included in `requirements/test/rocm.txt`):

```bash
uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
cp docs/gfx906/gfx906-blocking-sync.pth \
   .venv/lib/python3.12/site-packages/gfx906-blocking-sync.pth
uv pip install --python .venv/bin/python tblib
```

Verify the interpreter and device:

```bash
source tools/gfx906_debian/env.sh
.venv/bin/python - <<'PY'
import torch, triton
print(torch.__version__, torch.version.hip, triton.__version__)
print(torch.cuda.get_device_name(0))
PY
```

Expected: `torch 2.13.0+gfx906...`, `hip 7.14.60850`, `triton 3.8.0`, and
`AMD Instinct MI60 / MI50`.

## Building the C/HIP extensions

`pip install -e .` does not compile the extensions. Build them in-tree:

```bash
cd /path/to/vllm-gfx906-mobydick
source tools/gfx906_debian/env.sh
ROCM_PATH="$HOME/rocm-debian" \
  .venv/bin/python setup.py build_ext --inplace -j 8
```

Why the override differs from the runtime exports:

- The sourced env sets `ROCM_PATH=/usr` for normal Debian tooling, but `/usr`
  lacks the `/opt/rocm`-shaped `lib/llvm` and `amdgcn/bitcode` paths that
  PyTorch's build expects. `ROCM_PATH=$HOME/rocm-debian` supplies those
  symlinks plus the `rocm_smi` CMake bridge.
- `HIP_CLANG_PATH=/usr/lib/llvm-21/bin` is needed because Debian keeps clang
  and the device bitcode in the versioned LLVM tree.
- HIP translation units are memory-hungry; use `-j 8`–`-j 12`, not `-j 96`.
- `setup.py` may warn that the optional Rust extension (`vllm-rs`) was skipped
  because `cargo` is not installed; this does not affect the gfx906 Python/C++
  build.

A fresh build recompiles all HIP objects (minutes). Incremental rebuilds with
the same command are much faster.

## Recommended GLM-5.3-Flash serving command

This is the tested production recipe for 8× 32 GiB gfx906 GPUs (cleaned up
from the development launcher; qrep is now default-on in this tree).

### Checkpoint

- **Checkpoint:** [`canada-quant/GLM-5.3-Flash-W4A16-MTP`](https://huggingface.co/canada-quant/GLM-5.3-Flash-W4A16-MTP)
  (~178 GiB; 9 model shards plus `model-mtp-00001.safetensors`). Set `MODEL_DIR`
  to a local copy (the reference layout downloads the repository snapshot to
  one directory). The official `zai-org/GLM-5.3-Flash` is FP8; this is the
  community W4A16-MTP checkpoint.
- Routed MoE experts are checkpoint INT4 (group-128 symmetric, memoryless
  min-max); dense/shared/MLA/KDA linears are BF16 in the checkpoint and are
  loaded with `VLLM_GFX906_W4A8_TEST=all` into the single-layout W4A8 kernel at
  load time. That dense W4A8 quantization is lossy relative to the
  checkpoint's BF16 dense weights; routed experts are not requantized.
- **Model type:** `Glm5NextForConditionalGeneration` (`glm5_next`).

### Launch

Run this only when all eight GPUs are idle (stop other vLLM/llama.cpp
services first). `--gpu-memory-utilization 0.98` expects the cards to be
essentially free at startup.

Run from the repository root:

```bash
source tools/gfx906_debian/env.sh
MODEL_DIR=/path/to/GLM-5.3-Flash-W4A16-MTP

HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
VLLM_WORKER_MULTIPROC_METHOD=fork \
VLLM_GLM5NEXT_DENSE_MLA=0 \
VLLM_GLM5NEXT_DSA_FORCE=1 \
VLLM_GFX906_MQA_LOGITS_TILED=1 \
VLLM_GFX906_PAGED_MQA_TILED=1 \
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64 \
VLLM_GFX906_MLA_SPARSE_PREFILL=1 \
VLLM_GFX906_MLA_SPARSE_PREFILL_HIP=1 \
VLLM_GFX906_MQA_LOGITS_TUNE=1 \
VLLM_GFX906_PP_PACK_MHC=1 \
VLLM_GFX906_MOE_PREFILL_NOKSPLIT=1 \
VLLM_GFX906_MOE_FUSED2_TP4=1 \
VLLM_GFX906_MOE_G1V3=m2 \
VLLM_GFX906_GEMVM_KC_NOSPLIT=1 \
VLLM_GFX906_MLA_SPARSE_DECODE_HIP=1 \
VLLM_GFX906_MHC_HIP=1 \
VLLM_GFX906_KDA_AUX_HIP=1 \
M6_ROUTER_SPLITK=4 \
VLLM_PP_LAYER_PARTITION=26,19 \
VLLM_GFX906_DCP_DIRECT=1 \
VLLM_CUSTOM_ALLREDUCE_2SHOT_MAX_BYTES=1048576 \
VLLM_GFX906_W4A8_TEST=all \
VLLM_GFX906_MIXED_WINDOWS=1 \
VLLM_GFX906_MIXED_PREFILL_MS=700 \
VLLM_GFX906_MIXED_DECODE_MS=1000 \
VLLM_GFX906_MIXED_WAIT_PRIORITY_MS=50 \
VLLM_GFX906_PP_PHASE_PACK=2 \
  "$GFX906_REPO_ROOT/.venv/bin/vllm" serve \
      "$MODEL_DIR" \
      --served-model-name GLM-5.3-Flash \
      --enable-auto-tool-choice \
      --tool-call-parser glm47 \
      --reasoning-parser glm47 \
      --dtype float16 \
      --max-model-len 1048576 \
      --tensor-parallel-size 4 \
      --pipeline-parallel-size 2 \
      --decode-context-parallel-size 4 \
      --cp-kv-cache-interleave-size 64 \
      --max-num-batched-tokens 2048 \
      --long-prefill-token-threshold 512 \
      --gpu-memory-utilization 0.98 \
      --limit-mm-per-prompt.image 20 \
      --limit-mm-per-prompt.video 4 \
      --skip-mm-profiling \
      --max-num-seqs 4 \
      --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
      --host 0.0.0.0 \
      --port 8100
```

### What the settings do

- **Topology:** TP=4 × PP=2 (layers `26,19`), DCP=4 on 8 GPUs; MTP depth 2
  (`--speculative-config` with the checkpoint's built-in MTP head).
- **DCP:** `VLLM_GFX906_DCP_DIRECT=1` uses the gfx906 pull-based direct
  exchange for the DCP collectives; `--dcp-q-replicate` is now **on by default**
  for Glm5Next on ROCm (opt out with `VLLM_DCP_Q_REPLICATE=0` or
  `--dcp-q-replicate false`), so it is intentionally not repeated here.
- **Quantization:** `VLLM_GFX906_W4A8_TEST=all` quantizes the BF16 dense/
  shared/MLA/KDA/lm_head linears to the W4A8 single-layout kernel at load.
  Routed MoE prefill W4A8 is default-on (`VLLM_GFX906_W4A8_MOE_PREFILL=1` by
  default). Both are documented further in [`diagnostics.md`](diagnostics.md)
  and the W4A8 findings.
- **Mixed prefill/decode scheduling:** `VLLM_GFX906_MIXED_WINDOWS=1` with a
  700 ms prefill window, 1000 ms decode window, 50 ms wait-priority cut-in,
  plus `--long-prefill-token-threshold 512`. Without the 512-token threshold,
  long prefill chunks can stall decode for over a second.
- **PP phase packing:** `VLLM_GFX906_PP_PHASE_PACK=2` co-batches concurrent
  requests on the same decode phase; it is a throughput/latency policy knob
  for the common C=2 case.
- **Serving protocol:** `glm47` tool-call and reasoning parsers, auto tool
  choice, multimodal limits matching the tested recipe, and no
  `--enable-prefix-caching` (tested with it off on this rig).

On a successful boot the log prints the GPU KV cache size (on the verified
2026-12-18 boot: `3,663,489 tokens`, `3.49x` concurrency for 1,048,576-token
requests) and the MTP acceptance stats under load. Check `/v1/models` and a
short chat completion before declaring the service healthy.

## Other model notes

### Mistral Large 5 (NemoChonk)

The Mistral Large 5 support (32 GDP linear-attention + 8 sparse-MQA DSA
blocks, latent MXFP4 MoE, MTP head) is documented in
[`mistral-large5.md`](mistral-large5.md): the ROCm kernel fixes, tool-calling
grammar/parser notes, TP4×PP2 partition (`22,18`), IPC pull handoff, the
structured-output + async-spec-decode validation fix, mixed-window/phase-pack
scheduler settings, and the tested `--max-num-seqs 8` / gmu 0.94 / 1M-context
recipe.

### Gemma-4 (VL): per-layer attention backends, and which KV layout to use

Gemma-4's 30 layers split into 25 `sliding_attention` (hd 256) and 5
`full_attention` (hd 512) layers, and the model config forces `TRITON_ATTN` for
the whole model because no backend was believed to handle both. The fork can
dispatch per layer instead (`DEVLOG-gemma4-attn-backends.md`, issue #73):

```bash
# per-layer: CUSTOM (custom gfx906 FA) on the 25 hd-256 sliding layers,
# TRITON_ATTN on the 5 hd-512 layers (unfixable: D=512 does not fit 64 KiB LDS)
VLLM_GFX906_GEMMA4_MIXED_ATTN=1 vllm serve <gemma-4 snapshot> ...

# decode-heavy serving: keep the alias KV layout — the packed/Q8 default costs
# 30 % of short-context decode on this window-dominated model
GFX906_FA_LEGACY=1 VLLM_GFX906_GEMMA4_MIXED_ATTN=1 vllm serve <gemma-4 snapshot> ...
```

Measured on the 26B-A4B MoE (one MI50, util 0.90, maxlen 8192, bt4096, graphs,
multimodal enabled, client-side timing):

| arm | prefill 3.8 k | decode ~40 tok | decode ~2 k |
|---|---|---|---|
| `TRITON_ATTN` everywhere (default) | 865–870 tok/s | **94.8 t/s** | 67.4–67.5 t/s |
| mixed + **alias** KV | **1082–1083** | 85.3 | **67.5–67.6** |
| mixed + packed KV (`auto`) | 1072–1075 | 65.9 | — |

Notes: with the knob on, a *multimodal* gemma-4 is served with
`DYNAMO_TRACE_ONCE` automatically (the `VLLM_COMPILE` boot is intermittently
unstable, issue #74); text-only deployments keep the default compile mode. Image
prompts work in every arm above (answers text-identical to the Triton baseline).


## Tests

Install `tblib` (already in `requirements/test/rocm.txt`) before invoking
pytest, otherwise `tests/conftest.py` fails during collection:

```bash
source tools/gfx906_debian/env.sh
uv pip install --python .venv/bin/python tblib
.venv/bin/python -m pytest -q tests/v1/core/test_scheduler_phase_pack.py
```

GPU tests are standalone scripts and must not run while a server owns the GPUs:

```bash
HIP_VISIBLE_DEVICES=0 .venv/bin/python tests/gfx906_w4a8_single.py
HIP_VISIBLE_DEVICES=0 .venv/bin/python tests/gfx906_w4a8_moe_prefill.py
HIP_VISIBLE_DEVICES=0 .venv/bin/python tests/gfx906_w4a8_dense.py
HIP_VISIBLE_DEVICES=0 .venv/bin/python tests/gfx906_moe_tp4_opt.py
```

## Known caveats

- **RCCL is locally rebuilt.** Debian's packaged `librccl1` cannot do TP>1 on
  `gfx906`; build/keep `~/local/rccl-gfx906` ahead of `/usr` in
  `LD_LIBRARY_PATH` (the env script does). Rebuild after a ROCm/RCCL upgrade.
- **Profiling is limited by the stub.** Native `rocprofv3`/rocprofiler-sdk
  collection is not reliable on this Debian ROCm stack. Use the in-tree
  `VLLM_GFX906_STEP_TIMER`/`VLLM_GFX906_HOST_TIMER`, `VLLM_GFX906_SKEW_LOG_DIR`,
  and CUDA-event timing; see [`diagnostics.md`](diagnostics.md).
- **Dense W4A8 quality gate is still narrow.** `VLLM_GFX906_W4A8_TEST=all`
  changes dense numerics and should be validated on real prompts/PPL/agentic
  work before being treated as lossless. It is opt-in in the tree and enabled
  explicitly in this serving recipe.
- **`--gpu-memory-utilization 0.98` is deliberate** for the 1M-context
  GLM-5.3-Flash layout on 8× 32 GiB cards; startup fails if other processes
  hold GPU memory.
- Older Docker/`/opt/rocm` notes live in git history and in the per-model
  `DEVLOG-*.md` / `RELEASE-*.md` records; they may not describe this Debian
  host.
