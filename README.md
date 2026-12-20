# Project 906

Project 906 is a gfx906-focused fork of vLLM, developed on top of
[KIntegrated/vllm-gfx906-mobydick](https://github.com/KIntegrated/vllm-gfx906-mobydick),
which in turn builds on the original gfx906 port
[ai-infos/vllm-gfx906-mobydick](https://github.com/ai-infos/vllm-gfx906-mobydick)
and [nlzy/vllm-gfx906](https://github.com/nlzy/vllm-gfx906). For general vLLM
features, documentation and model support, see
[upstream vLLM](https://github.com/vllm-project/vllm).

The fork targets ROCm on gfx906 (GCN 5.1 / Vega20 - Instinct Mi50 and Mi60, Radeon
Pro VII, etc) and contains a large body of performance work specific to those cards,
including custom FlashAttention, fused/MoE decode kernels, speculative-decode paths,
long-context KV work, and quantized dense/MoE kernels. Design notes, benchmark records
and development findings live under [`docs/gfx906/`](docs/gfx906/).

In addition to model support and general gfx906 optimizations, this fork targets
performant, production-ready concurrent serving for multi-user and subagent workloads.
This means support for DCP (an approximate 4x increase in KV cache capacity over plain
TP4, at a small throughput cost), additional testing and optimization for concurrent
serving, and changes to vLLM's scheduler to enforce optimal batching and to maintain
decode responsiveness under concurrent prefill (even with the Mi50's 1000ms+ prefill
batch times).

Most new work in this repository is primarily LLM-generated (including by models served by
this very fork!). It serves both as a practical inference engine for its hardware, and as an
experiment in inference optimization using locally-served agents.

## Quick start

The current build/serve recipe is documented in
[`docs/gfx906/running.md`](docs/gfx906/running.md). In short:

- Use ROCm **7.14** with the AMD DKMS `amdgpu` driver where TP/P2P is needed;
  do not set `HSA_OVERRIDE_GFX_VERSION` on 7.14.
- `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` is required at import time.
- Build in-tree extensions with `setup.py build_ext --inplace` (see
  `running.md` for the complete venv and dependency setup).

## Performance (GLM-5.3-Flash)
Under the recommended configuration (TP4 + PP2 + DCP4) over 8 Mi50s, real agent
workloads (MTP, mixed prose, reasoning, and code, num_speculative_tokens=2) range
between 48 and 65 t/s in c=1 decode (with most requests at around 55) over the entire
context window. Aggregate c=2 decode is 65-70 t/s (~35 t/s per stream), while c=4 can
exceed 110 t/s.

Short, MTP-friendly c=1 completions can achieve 70+ t/s, and c=4 numbers up to 166 t/s
aggregate have been measured, but don't expect these in real usage.

Sustained c=1 prefill achieves approximately 780 t/s - prefix caching is reliable, so
this mostly matters during agent compactions. Coarse scheduling windows allow decode to
average above 35 t/s even under concurrent prefill, rather than dropping to 1-2 t/s.
Scheduling between prefill and decode windows is balanced automatically based on the
current mix of requests being processed.

At gpu-memory-utilization 0.98, total KV cache size is 3,663,489 tokens, enough
for 3.49 concurrent full-context 1,048,576 sessions. In practice, four sessions fits,
provided they *average* a context depth below ~915k tokens each.

See [`docs/gfx906/running.md`](docs/gfx906/running.md) for additional configuration
and model information, [`docs/gfx906/glm53-flash.md`](docs/gfx906/glm53-flash.md)
for GLM-5.3-Flash implementation and tuning notes, and
[`docs/gfx906/mistral-large5.md`](docs/gfx906/mistral-large5.md) for Mistral
Large 5 (NemoChonk) implementation, PP/IPC handoff, and tuned serving notes.

Users with short-context workloads may gain some performance, in both prefill and
decode, by disabling DCP. With DCP disabled, total KV cache is approximately 900k
tokens (and 1M context cannot be reached).

Experimental DSpark support is available, but performance is similar to slightly
below MTP on this model on the tested workloads. More code-heavy workloads may
consider evaluating it.

All performance figures are evaluated with full PCIe P2P between GPUs, on mixed
PCIe 3.0 x8 and x16, on [VBIOS 113-D1631700-111](https://gist.github.com/evilJazz/14a4c82a67f2c52a6bb5f9cea02f5e13).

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
[`docs/gfx906/diagnostics.md`](docs/gfx906/diagnostics.md) and the developer tools
reference [`docs/gfx906/tools.md`](docs/gfx906/tools.md).

## Status and scope

This fork is a work-in-progress performance tree, not a general-purpose vLLM
distribution. Features and defaults are tuned for the workloads and hardware
recorded in `docs/gfx906/`; validate quality and behavior for your own workload
before production use. For upstream vLLM installation, supported models,
multi-hardware support and API documentation, refer to
[vLLM](https://github.com/vllm-project/vllm) and
[its docs](https://docs.vllm.ai/en/latest/).
