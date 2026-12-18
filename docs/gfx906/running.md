# Running & building the gfx906 fork (Debian-native / 8× MI50)

This is the tested recipe for the current 8× MI50/MI60 (`gfx906`) development
and GLM-5.3-Flash serving configuration. It replaces the older single-MI60
Docker recipe: upstream and most third-party gfx906 documentation assume AMD's
ROCm installed under `/opt/rocm`, which no longer supports `gfx906`. On this
box ROCm comes from **Debian packages** (mixed `forky/sid` + `experimental`,
installed under `/usr`, with no `/opt/rocm`), and a few host bridges are needed
to use the community gfx906 PyTorch stack with it.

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
| Host | Debian GNU/Linux `forky/sid` (mixed); 8× AMD Instinct MI60/MI50 (`gfx906`), 32 GiB each |
| ROCm userspace | Debian packages: HIP runtime `libamdhip64-7 7.2.4-1~exp1`, `hipcc 7.0.2+dfsg-4`, LLVM/Clang `21.1.8`, rocBLAS/hipBLAS/hipBLASLt/rocFFT/hipFFT/hipRAND/rocRAND/hipSPARSE/hipSOLVER/hipSPARSELt `7.2.4`, HSA runtime `7.2.4`, `rocm-device-libs-21`; prefix `/usr` |
| PyTorch stack | `torch 2.13.0+gfx906` (`torch.version.hip == 7.14.60850`), `triton 3.8.0`, `flash_attn 2.8.3` (Triton-only), `amdsmi 26.5.0`, copied from the `unverbraucht/vllm-gfx906:0.31.0-rocm-7.14` image |
| Python | `3.12.16` in repo-local `.venv` |
| vLLM | `0.31.0` editable install, extensions built in-tree |
| Local RCCL | upstream `ROCm/RCCL` tag `rocm-7.2.4` built for `gfx906` in `~/local/rccl-gfx906` |

Debian's own `python3-torch` is CPU-only. The gfx906 `torch`/`triton`/`flash_attn`
stack here is the community wheel set from the Docker image above; do not
replace it with Debian's Python torch package.

## Debian ROCm packages

Enable Debian `experimental` alongside `forky` (on this box it is already in
`/etc/apt/sources.list`), then install the ROCm stack. The math/comm libraries
below are the `7.2.4` experimental line that matches `libamdhip64.so.7`:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  git cmake ninja-build ccache curl rsync python3-venv \
  hipcc hipify-perl rocm-cmake rocm-core rocminfo rocm-smi \
  clang-21 llvm-21 llvm-21-dev rocm-device-libs-21 \
  libamdhip64-dev libhiprtc7 libamd-comgr-dev \
  libhsa-runtime-dev libhsa-runtime64-1 libhsakmt1 \
  libnuma-dev libdrm-dev libsqlite3-dev libfmt-dev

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

`libmiopen1` is needed by the gfx906 torch stack's `dlopen` fallback, but on
Debian its `libboost-atomic1.90.0` dependency conflicts with the current Boost
1.92 suite; see the MIOpen bridge below. The workstation's bootstrap script,
kept outside the repo at `~/vllm-native-setup.sh`, records the package,
venv, and shim steps used to bring this host up (adjust it if Debian's
experimental dependency resolution changes).

## Required Debian bridges

### 1. `/opt/rocm`-shaped CMake prefix: `~/rocm-debian`

PyTorch's/vLLM's CMake `FindHIP` expects `${ROCM_PATH}/lib/llvm` and
`${ROCM_PATH}/amdgcn/bitcode`, while Debian puts them under `/usr/lib/llvm-21`
and `/usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode`. Create a symlink farm:

```bash
R=$HOME/rocm-debian
mkdir -p "$R/lib" "$R/include" "$R/bin" "$R/amdgcn"
ln -sfn /usr/lib/llvm-21 "$R/lib/llvm"
ln -sfn /usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode "$R/amdgcn/bitcode"
ln -sfn /usr/include "$R/include"
ln -sfn /usr/bin "$R/bin"
for so in libamdhip64 libhipblas libhipblaslt librocblas libhiprtc \
          libhiprtc-builtins libroctx64; do
  ln -sfn "/usr/lib/x86_64-linux-gnu/$so.so" "$R/lib/$so.so"
done
```

The full bootstrap also creates `lib/cmake/rocm_smi/rocm_smi-config.cmake`,
which maps PyTorch's expected `rocm_smi64` CMake target onto Debian's
`libamd_smi.so` (`librocm_smi64.so` is legacy). See
`~/vllm-native-setup.sh` for the complete file list.

Debian's HIP is not under `/opt/rocm` and the `/opt/rocm` ROCm 7.14 runtime
layout does not apply. Do **not** set `HSA_OVERRIDE_GFX_VERSION` on this stack —
`gfx906` is native in LLVM 21/the Debian ROCm packages.

### 2. Host shims in `/usr/local/lib`

Three gaps are filled outside the repo:

- **`librocprofiler-sdk.so.1`** — Debian has no `rocprofiler-sdk` package, but
  `libtorch_cpu.so` has a hard `DT_NEEDED` on it. A no-op provider in
  `/usr/local/lib` makes torch import and reports profiling unavailable.
  Consequence: native `rocprofv3`/rocprofiler-sdk attribution does **not**
  work on this Debian stack (the Debian HSA/HIP runtime is not linked to
  rocprofiler-register, so even a source-built `rocprofv3` collects zero
  records). Use the in-tree step timer, host timer, skew logs, and
  CUDA-event/HIP-trace methods instead; see
  [`diagnostics.md`](diagnostics.md).
- **`libgfx906-nccl-shim.so`** — the gfx906 torch build links six newer NCCL
  entry points (`ncclCommResume`, `ncclCommSuspend`, `ncclCommMemStats`,
  `ncclSignal`, `ncclWaitSignal`, `ncclPutSignal`, plus `ncclCommDump`) that
  Debian's `librccl 7.2.4` does not export. Build a tiny stub returning
  `ncclResult_t NOT_SUPPORTED` and preload it via `LD_PRELOAD` (see the env
  block below). Without this, `import torch` fails with
  `undefined symbol: ncclCommResume`.
- **MIOpen / Boost compatibility** — Debian's experimental `libmiopen1`
  depends on `libboost-atomic1.90.0`, while this suite ships Boost 1.92.
  Extract the runtime directly from the experimental `.deb` if apt refuses the
  boost dependency, then add a local compatibility symlink:

  ```bash
  cd /tmp && apt-get download -t experimental libmiopen1
  dpkg -x libmiopen1_*_amd64.deb /tmp/mio
  sudo cp /tmp/mio/usr/lib/x86_64-linux-gnu/libMIOpen.so.1.0 \
           /usr/lib/x86_64-linux-gnu/
  sudo ln -sf libMIOpen.so.1.0 /usr/lib/x86_64-linux-gnu/libMIOpen.so.1
  sudo ln -sf /usr/lib/x86_64-linux-gnu/libboost_atomic.so.1.92.0 \
              /usr/local/lib/libboost_atomic.so.1.90.0
  sudo ldconfig
  ```

  (and make sure `libMIOpen.so.1` is on the loader path).

### 3. Real gfx906 RCCL (required for TP > 1)

Debian's `librccl1 7.2.4-1~exp3` contains no usable `gfx906` device code: the
first collective fails (`hipFuncGetAttributes -> hipErrorInvalidKernelFile`,
then a segfault in `hipExtLaunchKernel`). Single-GPU runs work; TP=4 serving
does not. Upstream RCCL supports `gfx906`; build it from source with
`~/vllm-native/build-rccl-gfx906.sh`:

- `ROCm/RCCL` tag `rocm-7.2.4`, `GPU_TARGETS=gfx906`, `EXPLICIT_ROCM_VERSION=7.2.4`,
  `RCCL_ROCPROFILER_REGISTER=OFF` (the no-op profiling stub would otherwise
  abort it via `rocprofiler_set_api_table`).
- Build-time only: legacy `rocm_smi` headers/library from a ROCm image at
  `~/local/rocm-smi-shim` (Debian ships the newer `amd_smi` API).
- Device-code link uses `lld` and peaks around 9–12 GiB RSS for 20–30 min. Have
  swap active before building; the script refuses to link without it and kills
  `lld` if free RAM+swap drops below 2.5 GiB.
- Output: `~/local/rccl-gfx906/lib/librccl.so.1`. Prepend that directory to
  `LD_LIBRARY_PATH` (the env script below does this). Debian's `/usr` copy is
  left untouched.

## Environment

Source the workstation environment (or reproduce the exports below):

```bash
source ~/vllm-native-env.sh
```

The essential exports on this box are:

```bash
export PATH="$HOME/.local/bin:/home/user/vllm-gfx906-mobydick/.venv/bin:$PATH"
export ROCM_PATH=/usr
export HIP_PATH=/usr
export HIPCXX=/usr/lib/llvm-21/bin/clang
export HIP_CLANG_PATH=/usr/lib/llvm-21/bin
export PYTORCH_ROCM_ARCH=gfx906
export VLLM_GFX906_HIP_LIB_PATH=/usr/lib/x86_64-linux-gnu/libamdhip64.so.7
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="/usr/local/lib/libgfx906-nccl-shim.so${LD_PRELOAD:+:$LD_PRELOAD}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
if [ -f "$HOME/local/rccl-gfx906/lib/librccl.so.1" ]; then
  export LD_LIBRARY_PATH="$HOME/local/rccl-gfx906/lib:$LD_LIBRARY_PATH"
fi
export MAX_JOBS=${MAX_JOBS:-12}
export CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE:-Release}
```

Notes:

- `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` must be the bare word `TRUE`, not
  `"TRUE"` (literal quotes fail the strict checks in `vllm/platforms/rocm.py`
  and the gfx906 flash-attention shim). The venv's `flash_attn` is Triton-only.
- Do **not** export `ROCM_PATH=$HOME/rocm-debian` in a serving shell; keep that
  override only on the build command. Runtime `ROCM_PATH=/usr` keeps
  `rocm-smi`/`hipconfig` working.
- The `.pth` file `docs/gfx906/gfx906-blocking-sync.pth` is installed into the
  venv's `site-packages/` and flips HIP's device flags to blocking sync before
  torch initialises; without it TP workers can spin-wait on the host. Re-copy
  it after recreating the venv.
- `VLLM_GFX906_HIP_LIB_PATH` points at the real Debian `libamdhip64.so.7` so
  that the shim can find it before ordinary library resolution.

## Python environment

```bash
cd ~/vllm-gfx906-mobydick
uv venv --python 3.12 .venv
```

Install the gfx906 PyTorch stack from the Docker image, not Debian's CPU torch:

```bash
mkdir -p ~/gfx906-pkgs
docker run --rm --entrypoint bash \
  -v ~/gfx906-pkgs:/out \
  unverbraucht/vllm-gfx906:0.31.0-rocm-7.14 -c \
  'cd /usr/local/lib/python3.12/dist-packages && cp -a torch torchvision torchaudio triton flash_attn* amdsmi torchgen functorch* /out/'
cp -a ~/gfx906-pkgs/* .venv/lib/python3.12/site-packages/
```

Then install the Python dependencies (the set used to bootstrap this host is
recorded in `~/vllm-native-setup.sh`; it includes the project's pinned
pure-Python packages), symlink Debian's system `numba`/`llvmlite` because
their source build does not support Python 3.12 here, and make the editable
install:

```bash
# after copying the image packages + installing the pure-Python deps:
uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
cp docs/gfx906/gfx906-blocking-sync.pth \
   .venv/lib/python3.12/site-packages/gfx906-blocking-sync.pth
# test dependencies: requirements/test/rocm.txt includes tblib, pytest, etc.
uv pip install --python .venv/bin/python tblib
```

Verify the interpreter and device:

```bash
source ~/vllm-native-env.sh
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
cd ~/vllm-gfx906-mobydick
source ~/vllm-native-env.sh
ROCM_PATH=$HOME/rocm-debian \
  .venv/bin/python setup.py build_ext --inplace -j 8
```

Why the override differs from the runtime exports:

- The sourced env sets `ROCM_PATH=/usr` for normal Debian tooling, but
  `/usr` lacks the `/opt/rocm`-shaped `lib/llvm` and `amdgcn/bitcode` paths
  that PyTorch's build expects. `ROCM_PATH=$HOME/rocm-debian` supplies those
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

This is the tested production recipe adapted from the lab's `RUN_GLM.sh`
(cleaned up; qrep is now default-on in this tree):

### Checkpoint

- **Local path:** `/llm/vllm/GLM-5.3-Flash-W4A16-MTP` (~178 GiB; 9 model shards
  plus `model-mtp-00001.safetensors`).
- **Provenance:** the community
  [`canada-quant/GLM-5.3-Flash-W4A16-MTP`](https://huggingface.co/canada-quant/GLM-5.3-Flash-W4A16-MTP)
  checkpoint (the official `zai-org/GLM-5.3-Flash` is FP8). Routed MoE experts
  are checkpoint INT4 (group-128 symmetric, memoryless min-max); dense/shared/
  MLA/KDA linears are BF16 in the checkpoint and are loaded with
  `VLLM_GFX906_W4A8_TEST=all` into the single-layout W4A8 kernel at load time.
  That dense W4A8 quantization is lossy relative to the checkpoint's BF16
  dense weights; routed experts are not requantized.
- **Model type:** `Glm5NextForConditionalGeneration` (`glm5_next`).

### Launch

Run this only when all eight GPUs are idle (stop `vllm.service`/`castagna-veloce`
and any other GPU process first). `--gpu-memory-utilization 0.98` expects the
cards to be essentially free at startup.

```bash
source ~/vllm-native-env.sh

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
  ~/vllm-gfx906-mobydick/.venv/bin/vllm serve \
      /llm/vllm/GLM-5.3-Flash-W4A16-MTP \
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
  exchange for the DCP collectives; `--dcp-q-replicate` is now **on by
  default** for Glm5Next on ROCm (opt out with `VLLM_DCP_Q_REPLICATE=0` or
  `--dcp-q-replicate false`), so it is intentionally not repeated here.
- **Quantization:** `VLLM_GFX906_W4A8_TEST=all` quantizes the BF16 dense/
  shared/MLA/KDA/lm_head linears to the W4A8 single-layout kernel at load.
  Routed MoE prefill W4A8 is default-on (`VLLM_GFX906_W4A8_MOE_PREFILL=1` by
  default). Both are documented further in
  [`diagnostics.md`](diagnostics.md) and the W4A8 findings.
- **Mixed prefill/decode scheduling:** `VLLM_GFX906_MIXED_WINDOWS=1` with a
  700 ms prefill window, 1000 ms decode window, 50 ms wait-priority cut-in,
  plus `--long-prefill-token-threshold 512`. Without the 512-token threshold,
  long prefill chunks can stall decode for over a second.
- **PP phase packing:** `VLLM_GFX906_PP_PHASE_PACK=2` co-batches concurrent
  requests on the same decode phase; it is a throughput/latency policy knob
  for the common C=2 case.
- **Serving protocol:** `glm47` tool-call and reasoning parsers, auto tool
  choice, multimodal limits matching the production launcher, and no
  `--enable-prefix-caching` (the model card recipe has it off on this rig).

On a successful boot the log prints the GPU KV cache size (on the verified
2026-12-18 boot: `3,663,489 tokens`, `3.49x` concurrency for 1,048,576-token
requests) and the MTP acceptance stats under load. Check `/v1/models` and a
short chat completion before declaring the service healthy.

## Tests

Install `tblib` (already in `requirements/test/rocm.txt`) before invoking
pytest, otherwise `tests/conftest.py` fails during collection:

```bash
source ~/vllm-native-env.sh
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
  `gfx906`; keep `~/local/rccl-gfx906` ahead of `/usr` in `LD_LIBRARY_PATH` (the
  env script does). The local build must be redone after a ROCm/RCCL upgrade.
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
  `DEVLOG-*.md` / `RELEASE-*.md` records; they do not describe this Debian
  host.
