# vLLM for gfx906 (MI50 / MI60)

This repository is a gfx906-focused fork of **vLLM**, developed on top of
[KIntegrated/vllm-gfx906-mobydick](https://github.com/KIntegrated/vllm-gfx906-mobydick),
which in turn builds on the original gfx906 port
[ai-infos/vllm-gfx906-mobydick](https://github.com/ai-infos/vllm-gfx906-mobydick)
and [nlzy/vllm-gfx906](https://github.com/nlzy/vllm-gfx906). For general vLLM
features, documentation and model support, see
[upstream vLLM](https://github.com/vllm-project/vllm).

The fork targets ROCm on gfx906 (`MI50`/`MI60`, CDNA1 / Vega20) and carries a
large body of performance work specific to those cards, including custom
FlashAttention, fused/MoE decode kernels, speculative-decode paths, long-context
KV work, and quantized dense/MoE kernels. Design notes, benchmark records and
historical findings live under [`docs/gfx906/`](docs/gfx906/).

## Quick start

The current build/serve recipe is documented in
[`docs/gfx906/running.md`](docs/gfx906/running.md). In short:

- Use ROCm **7.14** with the AMD DKMS `amdgpu` driver where TP/P2P is needed;
  do not set `HSA_OVERRIDE_GFX_VERSION` on 7.14.
- `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` is required at import time.
- Build in-tree extensions with `setup.py build_ext --inplace` (see
  `running.md` for the complete venv and dependency setup).

## Notable gfx906 paths

- custom gfx906 FlashAttention backend (including packed/quantized KV layouts);
- FP16/W8/W4A8 dense GEMM/GEMV kernels and gx906 MoE decode/prefill kernels;
- MTP / speculative decoding support and fused decode kernels;
- DCP (decode context parallel) support, including query replication and
  custom-AR exchanges;
- configurable prefill/decode scheduling windows for mixed workloads.

Most optimizations are controlled by environment variables so they can be
A/B tested or disabled without rebuilding. Commonly relevant settings:

- `VLLM_GFX906_W4A8_TEST=all` — load-time W4A8 quantization of currently
  BF16 dense/shared/MLA/KDA/lm_head linears (opt-in; changes weight numerics).
- `VLLM_GFX906_W4A8_MOE_PREFILL=1` — W4A8 routed-MoE prefill (default on).
- `VLLM_DCP_Q_REPLICATE=1` — DCP query replication (default on for gfx906
  Glm5Next with DCP; opt out with `0`).
- Mixed prefill/decode scheduling for PP/DCP workloads:
  `VLLM_GFX906_MIXED_WINDOWS=1`, `VLLM_GFX906_MIXED_PREFILL_MS`,
  `VLLM_GFX906_MIXED_DECODE_MS`, `VLLM_GFX906_MIXED_WAIT_PRIORITY_MS`,
  `VLLM_GFX906_PP_PHASE_PACK=2`.

Diagnostic and profiling instrumentation is off unless explicitly enabled; see
[`docs/gfx906/diagnostics.md`](docs/gfx906/diagnostics.md).

## Status and scope

This fork is a work-in-progress performance tree, not a general-purpose vLLM
distribution. Features and defaults are tuned for the workloads and hardware
recorded in `docs/gfx906/`; validate quality and behavior for your own workload
before production use. For upstream vLLM installation, supported models,
multi-hardware support and API documentation, refer to
[vLLM](https://github.com/vllm-project/vllm) and
[its docs](https://docs.vllm.ai/en/latest/).
