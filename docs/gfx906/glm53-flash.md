# GLM-5.3-Flash on gfx906: implementation and configuration notes

This page summarizes the gfx906-specific paths used by GLM-5.3-Flash
(`Glm5NextForConditionalGeneration`) and the configuration validated on 8×
MI50/MI60 (32 GiB) cards. See [`running.md`](running.md) for the tested build
and serving command, and [`diagnostics.md`](diagnostics.md) for profiling and
logging switches.

## Model and tested topology

- **Checkpoint:** [`canada-quant/GLM-5.3-Flash-W4A16-MTP`](https://huggingface.co/canada-quant/GLM-5.3-Flash-W4A16-MTP)
  (~178 GiB including the built-in MTP head). This is a community W4A16-MTP
  checkpoint; the official `zai-org/GLM-5.3-Flash` checkpoint is FP8.
- **Checkpoint numerics:** routed MoE experts are INT4 (group-128 symmetric,
  memoryless min-max); dense/shared/MLA/KDA linears are stored in BF16 and are
  cast to FP16 at load because gfx906 has no usable BF16 path.
- **Topology:** TP=4 × PP=2 (layer partition `26,19`), DCP=4 on 8 GPUs,
  `--cp-kv-cache-interleave-size 64`, `--max-model-len 1048576`,
  `--max-num-batched-tokens 2048`, `--max-num-seqs 4`, and MTP with
  `num_speculative_tokens=2`.
- **KV capacity:** at `--gpu-memory-utilization 0.98` the engine reports
  3,663,489 KV tokens, i.e. 3.49× concurrency for 1M-token requests (four
  sessions fit if their average depth stays below ~915k tokens).

The model uses a sparse MLA attention path (DSA indexer with top-k selection),
hybrid KDA/MLA layers, routed MoE experts with a shared expert, and mHC
hyper-connections. TP4+PP2 is the tested production topology; TP8 was used in
earlier development but is not the recommended configuration.

## Sparse MLA and indexer path

The gfx906 backend does not use AITER (CDNA3+). Instead:

- `VLLM_GLM5NEXT_DSA_FORCE=1` lets the indexer fall through to the gfx906/Triton
  top-k path instead of the AITER-only branch.
- `VLLM_GFX906_MQA_LOGITS_TILED=1` and `VLLM_GFX906_PAGED_MQA_TILED=1` select
  the tiled MQA logits kernels for prefill and paged decode;
  `VLLM_GFX906_MQA_LOGITS_TUNE=1` enables their launch-config tuning.
- `VLLM_GFX906_TILED_TOPK=auto` gates the tiled top-k on context length
  (`VLLM_GFX906_TILED_TOPK_MIN_CTX`, default 32768); the tile width is
  `VLLM_GFX906_TILED_TOPK_TILE` (default 8192).
- `VLLM_GFX906_MLA_SPARSE_PREFILL=1` / `VLLM_GFX906_MLA_SPARSE_PREFILL_HIP=1`
  select sparse MLA prefill (native HIP kernel where its shape guards pass,
  otherwise the Triton fallback).
- `VLLM_GFX906_MLA_SPARSE_DECODE_HIP=1` enables the native sparse decode path;
  `VLLM_GFX906_SPARSE_CG=1` (default) keeps CUDA graphs enabled on the sparse
  path.
- `VLLM_GFX906_SPARSE_FUSED_DRAFT=1` (default) fuses the MTP draft path into
  the sparse decode path; the metadata builder supports in-place draft decode
  metadata updates, avoiding an eager rebuild per draft step.
- `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` bounds the indexer logits scratch.
- `VLLM_GLM5NEXT_DENSE_MLA=1` is a bring-up/fallback switch to dense MLA
  attention; leave it `0` for normal serving.

The indexer's fallback logits path is not correct for multi-row MTP inputs
(`next_n > 1`); the gfx906 path uses the capture-safe paged logits kernel for
those rows. `VLLM_GFX906_MLA_SPARSE_ATTN_SPLITS` controls sparse-decode split-K
(`auto` default).

## DCP and collective communication

- `--decode-context-parallel-size 4` with `VLLM_GFX906_DCP_DIRECT=1` routes DCP
  collectives through the gfx906 pull-based direct exchange rather than RCCL.
- **Query replication** is the default for Glm5Next on ROCm:
  `set_dcp_defaults(comm_backend="ag_rs", q_replicate=True)` in
  `vllm/model_executor/models/config.py`. It removes the per-layer query
  all-gather in prefill and improves both decode and prefill, at a small KV
  capacity cost. Opt out with `VLLM_DCP_Q_REPLICATE=0` or
  `--dcp-q-replicate false`. `a2a` is also available via
  `--dcp-comm-backend`, but was slightly slower than `ag_rs` on GLM5Next.
- `VLLM_GFX906_CUSTOM_AR=1` (default) enables the custom gfx906 all-reduce
  path. The pull kernel uses an explicit payload buffer; the two-shot staging
  ceiling is raised with `VLLM_CUSTOM_ALLREDUCE_2SHOT_MAX_BYTES=1048576` so
  larger DCP/top-k payloads stay on the fast path.
- A flag-based cross-GPU one-shot all-reduce is **not safe** on this PCIe mesh:
  published-flag ordering cannot be trusted without a coherent read. Keep
  collectives in the pull/reduce-scatter path rather than re-enabling a
  one-shot flag protocol.
- `VLLM_GFX906_DCP_FUSED_COMBINE=1` is an experimental single-collective fused
  decode combine; it is off by default and declines during graph capture.

## MoE path

- Routed experts stay in the checkpoint's W4A16 layout; they are not
  requantized at load. The gfx906 WNA16 MoE kernels handle decode and prefill.
- `VLLM_GFX906_W4A8_MOE_PREFILL=1` (default on) uses the W4A8 MoE prefill
  kernel for the routed-expert prefill path.
- Relevant knobs used by the tested recipe: `VLLM_GFX906_MOE_DIRECT_TOPK=1`
  (default), `VLLM_GFX906_MOE_FUSED2=1` (default),
  `VLLM_GFX906_MOE_FUSED2_TP4=1` (enables the K=512 fused2 path at TP4),
  `VLLM_GFX906_MOE_PREFILL_NOKSPLIT=1`, `VLLM_GFX906_MOE_G1V3=m2`,
  `M6_ROUTER_SPLITK=4`, and `VLLM_GFX906_ROUTER_M6=1`.
- The fused M=1 decode path (direct-store gemm1, fused2 clamped-SwiGLU + gemm2
  + top-k reduce) is default-enabled where its shape predicates hold; the
  legacy K-split atomics path is the fallback. The fused paths are
  deterministic (fixed reduction order, no atomics).

## Dense linear quantization (W4A8)

`VLLM_GFX906_W4A8_TEST` is **opt-in** (`shared`, `mla`, `kda`, `dense`,
`lm_head`, `all`). At model load it quantizes the selected BF16 linears to
group-128 symmetric INT4 and repacks them into the single-layout W4A8 kernel
(`csrc/rocm/w4a8_single_gemm_gfx906.cu`), deleting the FP16 copy. This
improves decode latency and frees weight memory/KV capacity, but it changes
numerics relative to the BF16 dense weights. The existing quality gate is
narrow (small prompt set): validate on real workloads/PPL/agentic traffic
before treating it as lossless. Routed experts are left untouched.

Deliberately not quantized to W4A8: `kv_b_proj` and the fused KDA `f_b`/`g_b`
projections (their FP16 fused kernels are faster). W8A16 load-time
quantization was evaluated and not promoted: it did not improve served decode
and costs KV capacity when the FP16 fallback is retained.

## mHC, KDA, and layer-level kernels

- `VLLM_GFX906_MHC_HIP=1` enables the gfx906 mHC HIP kernels (the native
  fallback otherwise decomposes mHC into many small PyTorch ops).
- `VLLM_GFX906_MHC_PRE_OP=tcontig` (or `reduce`) replaces the pathological
  transposed fp32 pre-projection GEMM with a pre-transposed weight layout /
  reduction kernel. `VLLM_GFX906_PP_PACK_MHC=1` packs the mHC state across PP
  stages.
- `VLLM_GFX906_HC_ITERS` can override the mHC Sinkhorn iteration count for
  experiments. Default is 20; lower values change numerics materially
  (iterations 16 is near the run-to-run noise floor, 8 and 4 are not).
  Do not lower it in production without a numerics gate.
- `VLLM_GFX906_KDA_AUX_HIP=1` enables the HIP KDA auxiliary kernels;
  `VLLM_GFX906_GEMVM_KC_NOSPLIT=1` and `VLLM_GFX906_SPEC_GEMM=1` control the
  small-M / speculative dense GEMV dispatch.

## Scheduler, mixed prefill/decode windows, and PP phase packing

These are serving-policy switches; they are off by default in the core tree and
enabled by the recommended launcher.

- `VLLM_GFX906_MIXED_WINDOWS=1` divides engine time into coarse prefill and
  decode windows instead of allowing a long prefill chunk to stall decode for
  seconds. Tunables: `VLLM_GFX906_MIXED_PREFILL_MS` (default 1000),
  `VLLM_GFX906_MIXED_DECODE_MS` (default 1000),
  `VLLM_GFX906_MIXED_WAIT_PRIORITY_MS` (default 50),
  `VLLM_GFX906_MIXED_PREFILL_A` / `_B` (work-estimation coefficients), and
  `VLLM_GFX906_MIXED_DECODE_STEP_MS` (default 35).
- Pair with `--long-prefill-token-threshold 512`; without it, prefill chunks
  can keep decode stalled for >1 s.
- `VLLM_GFX906_PP_PHASE_PACK=2` assigns concurrent decode requests to the same
  PP phase so they co-batch into a single decode step (M=6 at C=2) rather than
  alternating opposite phases. This is a throughput/latency policy knob tuned
  for the common C=2 workload.
- `--decode-stagger` controls decode request staggering; the tested recipe
  uses the scheduler defaults with phase packing.

Mixed workloads have a trade-off: prefill windowing increases total prefill
wall time (the prefill work is split into smaller chunks) and streaming decode
can pause for roughly a scheduler window plus chunk time during a large
prefill. Decode no longer collapses to ~1 token/s while a long prefill runs.

## Performance characteristics and limits

- Measured on 8× MI50 with the tested topology: real agentic workloads at
  c=1 decode ~48–65 tok/s, c=2 aggregate ~65–70 tok/s, c=4 >110 tok/s, and
  sustained c=1 prefill ~780 tok/s (see README for the exact ranges).
- The decode step spends most of its time in the serialized layer/attention/
  MoE/mHC path and in TP/PP collectives, not in kernel launch overhead; the
  step is latency-bound rather than pure HBM-bandwidth-bound. Prefill is
  dominated by sparse attention and MoE prefill.
- Host and device overlap is significant; wall-time step measurements must be
  read with their timer mode (`VLLM_GFX906_STEP_TIMER_SYNC=0` is host-paced,
  synchronized mode changes pacing and is for measurement only).
- Profiling on the Debian-native stack is limited: `rocprofv3`/rocprofiler-sdk
  on the Debian ROCm runtime does not collect records (the gfx906 torch build
  uses a no-op provider stub). Use the in-tree step/Host timers, skew logs,
  CUDA-event timing, and the HIP API trace helper; see
  [`diagnostics.md`](diagnostics.md).
- PD (prefill/decode) disaggregation is not practical on 8× 32 GiB GPUs for
  this checkpoint: a second set of weight replicas does not fit.
- Dense W4A8 and the scheduler windows are opt-in and workload-sensitive;
  validate quality and latency against your own workload before using them in
  production.
