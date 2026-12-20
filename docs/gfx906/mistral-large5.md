# Mistral Large 5 on gfx906: implementation and configuration notes

This page summarizes the gfx906 paths used by Mistral Large 5
(`MistralLarge5ForConditionalGeneration`, also served as a smaller
"NemoChonk-Nano" checkpoint) and the configuration measured on 4× MI50/MI60
(32 GiB) cards. See [`running.md`](running.md) for the tested build and
[`diagnostics.md`](diagnostics.md) for profiling switches.

## Model and tested topology

- **Architecture:** 72 sublayers that form 40 decoder blocks: 32 Gated
  DeltaProduct (GDP) linear-attention blocks and 8 DSA sparse-MQA blocks;
  latent shortcut MoE with 512 routed experts (top-10) plus one shared expert;
  three wide residual streams; a sequential MTP head. The DSA indexer keeps an
  FP8 key cache and the attention KV cache is `fp8_ds_mla` (528-byte rows).
- **Topology:** TP=4 on four GPUs (no pipeline parallel, no DCP), MTP with
  `num_speculative_tokens=3`, `--max-model-len 262144`, block size 256,
  `--max-num-batched-tokens 2048`, `--gpu-memory-utilization 0.85`,
  `FULL_DECODE_ONLY` graphs. Cold boot 114–170 s; 15.2 GiB of weights per rank;
  the engine reports 513k–584k KV tokens (2.0–2.3× at 262k), the spread coming
  from the block-size negotiation between the mamba state and the KV groups.
- The checkpoint's MoE routed experts are stored OCP MXFP4 (`uint8` codes plus
  per-32 E8M0 scales) and are kept in that layout; the rest of the model is
  served in FP16. `params.json` asks for an FP32 unembedding head
  (`unemb_logits_in_fp32`), which becomes `head_dtype: float32`.

## Tool calling

`--tool-call-parser mistral --reasoning-parser mistral` with
`--enable-auto-tool-choice` works for `tool_choice` = `auto`, `required`,
`none` and a named function. Two things are worth knowing:

- `mistral-common` 2.0 changed `GrammarFactory.get_lark_from_jinja`: it requires
  the `force_tool_names` keyword and rejects a `NamedToolChoice` value. The
  parser detects the keyword by signature, and expresses a named choice as
  `required` mode over a one-tool list, which is the same constraint. Older
  `mistral-common` releases do not accept the keyword and are unaffected.
- A named tool choice with `parallel_tool_calls` left at its default (`true`)
  lets the grammar emit repeated calls, and the model does repeat the same call
  until `max_tokens`. Send `parallel_tool_calls: false` to get exactly one call
  and a clean stop.

## Kernels that had to be enabled or fixed for ROCm

The model's own kernels were written against CUDA and silently fell back on
gfx906; several also failed to compile for a second, HIP-specific reason.

- **Triton path gates.** `wide_residual`, `mlp`, `moe`, `indexer` and
  `sparse_mqa` gate their fused kernels on `current_platform.is_cuda()`. On
  gfx906 that meant a wide-residual read + write + two RMSNorms decomposed into
  ~6 PyTorch ops per sublayer read, a sorted top-k router, a four-op
  clamped-ReLU² activation, and an unfused indexer quantize/pad/clear. They are
  now gated on `is_cuda() or is_rocm()`.
- **HIP libdevice.** `_rms_norm_store` and `_fused_wide_read_rms_norm_kernel`
  call `libdevice.div_rn`, which HIP's `triton.language.extra.hip.libdevice`
  does not provide, so the fused wide-residual kernel did not compile at all.
  They divide with `/` on ROCm (same IEEE division); `USE_DIV_RN` is a kernel
  constexpr so the CUDA path keeps `div_rn`.
- **`gdn_decode_prep` launch.** The fused width-4 conv plus decay/beta
  projection passed `maxnreg=` (and a stray `launch_pdl`) as Triton keyword
  arguments, which this Triton rejects, so any decode batch above 24 tokens
  raised `KeyError` while capturing the decode graph. They are passed only on
  CUDA.
- **`is_arch_support_pdl`.** PDL is not available on gfx906, so the `LAUNCH_PDL`
  branches are inert; the kernels are launched without them.

## GDP (Gated DeltaProduct) decode path

- The conv + decay/beta projection is fused (`gdn_decode_prep`, GEMV below 25
  tokens, split-K tensor-core GEMM above) and costs ~9 µs/layer at M=4.
- The log decays and update strengths run in one kernel (`gdp_gates`) instead of
  softplus → exp → mul → sigmoid in four.
- The delta rule itself is the vendored Flash Linear Attention recurrent kernel
  on ROCm: the Cake (FlashInfer) and cuDNN Frost engines are SM100-only, and
  `_use_fused_decode_prep` is therefore allowed without a Cake window on ROCm.
- State dtype follows the cache config (FP32 recurrent state, FP16 conv state).

## MoE, dense linears, and the unembedding head

- Routed experts use the native MXFP4 kernels
  (`csrc/rocm/mxfp4_moe_gfx906.cu`): a W4A16 direct-topk decode path and a
  grouped BM=8 W4A8 path for prefill. The router (sigmoid + load-balancing bias
  + top-k) runs in one kernel.
- Dense and non-expert projections use the existing gfx906 FP16 GEMV/GEMM
  family. The M≤4 GEMV (`dense_gemv_m4_gfx906`) **folds split-K into a single
  pass by default**: one block reduces every shard in fixed order in FP32
  registers and stores once, which is both deterministic and 0–31 % faster than
  the CAS tiling it replaced (it drops a memset and the per-shard FP16
  rounding). `VLLM_GFX906_GEMV_M4_SPLITK=1` restores the CAS tiling.
- `dense_gemv_f32_m_gfx906` is an FP32-output sibling of that kernel, used for
  the FP32 unembedding head: `torch.mm(out_dtype=float32)` reaches 2.35 ms for
  the 65536×3072 head shard on this stack, against 0.51 ms for the row-parallel
  FP16 dot with FP32 accumulate. The generic path stays for every other shape.
- The MTP draft head uses `LocalArgmaxMixin`, so a draft step all-reduces
  (value, index) pairs instead of gathering the full 262k-vocab logits. The
  drafter cost 12.4 → 6.0 ms/step.

## Scheduler: mixed windows, PP phase packing, long-prefill threshold

Three scheduler mechanisms the fork already carries are model-agnostic (all read
from the environment in `v1/core/sched/scheduler.py`) and are worth enabling for
this model:

- `VLLM_GFX906_MIXED_WINDOWS=1` (`_MIXED_PREFILL_MS=700`, `_MIXED_DECODE_MS=1000`,
  `_MIXED_WAIT_PRIORITY_MS=50`) divides engine time into coarse prefill and decode
  windows instead of letting a long prefill stall every decode step.
- `--long-prefill-token-threshold 512` pairs with it so a long prompt is chunked.
- `VLLM_GFX906_PP_PHASE_PACK=2` (only meaningful with `pipeline_parallel_size > 1`)
  staggers decode requests across PP phases: a request decodes on steps where
  `step % pp == phase`, packing up to `2` per phase, which is what gives a
  pipeline stages independent work instead of one batch everybody waits on.

Measured. **Read the denominators**: the earlier wall-inclusive numbers
(generated tokens / whole wall time) include TTFT and, in the long arm, the
prefill of every prompt, so they are not decode rates. Steady-state decode is
per request `gen / (finish - ttft)`, aggregated over the window where every
request is decoding:

| arm (TP4 / TP8, windows on) | c=1 decode | c=2 aggregate | c=4 aggregate | c=4 per stream |
|---|---:|---:|---:|---:|
| TP4, 48-token prompt / 128 gen | 73.3 | 109.7 | **170.6** | 35.5-43.7 |
| TP8, 48-token prompt / 128 gen | 68.1 | 128.6 | **189.1** | 42.9-47.9 |
| TP4, 1765-token prompt / 64 gen | 65.0 | 127.1 | **163.1** | - |
| TP8, 1765-token prompt / 64 gen | 79.8 | 128.9 | **196.6** | - |

Concurrency therefore scales ~2.3-2.5x from c=1 to c=4 and the 1765-token arm is
prefill-dominated in wall time (4 x 1765 prompt tokens against 4 x 64 generated),
so its wall-inclusive rate is a mixed metric and must not be quoted as a decode
rate.

The scheduler-flag comparison below uses the wall-inclusive metric for every arm
(same workload in each row), so it is a valid A/B of the flags — not of the
hardware's steady-state concurrency:

| arm | c1 | c2 | c4 | long c1 decode | long c2 | long c4 |

| arm | c1 | c2 | c4 | long c1 decode | long c2 | long c4 |
|---|---:|---:|---:|---:|---:|---:|
| TP4, no scheduler flags | 55.0 | 72-78 | 104-113 | - | - | - |
| TP4 + windows | 51.8 | **82-85** | 105-109 | 71.2 | **49.1** | **60.1** |
| TP8, no scheduler flags | 55.6 | 71-85 | 115-123 | 71.6 | 48.5 | 58.5 |
| TP8 + windows | 56.9 | **87-89** | 119-122 | 70-72 | **52.1** | **65.2** |
| TP4xPP2, no scheduler flags | 49.9 | 45-60 | 68 | 61.8 | 34.0 | 42.1 |
| TP4xPP2 + windows + phase pack | 53.2 | **74-80** | 69 | **67.4** | **45.4** | **46.2** |

(`long cN` in that table is generated tokens over the whole wall, prefill
included — compare rows against each other, do not read it as a decode rate.)

So the flags are a free 10-14 % at c=2 and 11 % on long-prompt concurrency, and
phase packing finally gives PP a filled pipeline (PP2 c=2 nearly doubles) — but
PP still trails by ~40 % at c=4 on a single model, because the per-step
cross-stage handoff dominates. Recommended: TP4 + windows on four GPUs, TP8 +
windows on eight (only ~10 % faster than TP4 at c=4, but 2.4x the KV capacity).
For a pure single-stream latency benchmark, leaving the windows off is slightly
better on four GPUs.

Current TP4xPP2 config (22,18 / gmu 0.94 / MTP k=2 / IPC handoff, short
48-token-prompt, 128 generated, c=1-4, per-request decode and aggregate over the
common decode window) with `VLLM_GFX906_PP_PHASE_PACK=2` and the pull all-reduce
two-shot ceiling raised to 1 MiB (`VLLM_CUSTOM_ALLREDUCE_2SHOT_MAX_BYTES=1048576`):
c=1 ~104 tok/s; c=2 aggregate **134-140** tok/s (71-80 per stream) against
**84-85** without phase packing; c=4 aggregate **111-116** tok/s (30-32 per
stream) against **98** without it. Phase packing is the clear win at c>=2;
the 1 MiB two-shot ceiling keeps the wider-batch wide-residual all-reduces on
the pull kernel (the 216 KiB 12-token reduce is above the 128 KiB default).
`VLLM_GFX906_MQA_LOGITS_TUNE=1` showed no clear prefill gain in this sample and
is not in the default recipe. For comparison on the same code, TP8 (no PP,
gmu 0.94, max-model-len 262144) measured 122-125 tok/s at c=1, 174 at c=2 and
**206-210 at c=4** (52-62 per stream) with 2,031,616 KV tokens (7.75x at 262k):
the ~200 tok/s c=4 figures belong to a TP8/TP4 topology, not TP4xPP2, whose
pipeline handoff bounds concurrent step overlap. TP4xPP2 remains the topology
for the 3.5M-token / 1M-context capacity target.

## Pipeline parallelism

TP4×PP2 (8 GPUs) serves this model, including the MTP drafter, and is the
topology to use when KV capacity matters: each stage allocates KV for its own
layers only, so the engine reports 2,421,051 tokens (9.24× concurrency at
262k) against 584,550 (1.96×) for TP4 on four GPUs. The drafter runs where
sampling happens (the last stage), which does not hold the target's input
embedding, so each stage that builds a drafter loads `tok_embeddings.weight`
itself (`has_own_embed_tokens` is True when `pp_size > 1`); that table is
TP-sharded, so a TP4 stage pays ~400 MiB, and on a single stage the drafter
still shares the target's table and duplicates nothing.

Measured at batch 1-4 with a 49-token prompt and 128 generated tokens, PP2
halves the device span (12.2-14.4 ms against 23.2 ms) but is slower end to end
(49.9 / 45-60 / 68 tok/s at C=1/2/4 against 55 / 72-78 / 104-113 for TP4 on four
GPUs): the per-step inter-stage handoff costs more than the halved stage work at
these batch sizes. Treat PP here as a capacity choice, and note that a
single-request decode keeps both stages serialized, so it does not by itself
overlap the drafter with the target.

## Structured-output grammar and async speculative decoding

Every Mistral chat request on this server carries a Lark template grammar:
`MistralParser.adjust_request` (`vllm/parser/mistral.py`) installs
`StructuredOutputsParams(grammar=...)` for tokenizers with grammar support, so
even plain chat with no tools is a structured-output request. With async
scheduling + speculative decoding the scheduler only holds `-1` placeholder spec
tokens (the real drafts live in the worker). Two things went wrong there:

- `get_grammar_bitmask` computed `num_acceptable_drafts` from the scheduled spec
  tokens after `strip_speculative_padding`. For an all-`-1` async placeholder
  list that is `0`, so the worker's `grammar_invalid_drafts` masked every draft
  position to `-1` and the rejection sampler rejected every draft. Chat
  acceptance collapsed to ~0 at c>=3 (e.g. c=4: 8-14 accepted of ~490 draft
  tokens), halving decode throughput.
- The deferred path that is supposed to fix this calls
  `take_draft_token_ids` after waiting for an earlier batch's output, then
  validates the drafts returned for `deferred_scheduler_output`. On PP2 with
  phase packing, consecutive steps carry different request sets (two phases
  interleaved), and the old handler only kept the most recent sampled batch's
  draft tokens. The request ids did not match, so the deferred batch kept its
  `-1` placeholders and was rejected as above.

Fix (commit at `2026-12-20`, tested with the `22,18`/IPC configuration):

- `AsyncScheduler` marks `pending_structured_output_tokens` when a structured
  request has scheduled placeholder spec tokens, forcing the deferred draft
  validation path regardless of `num_output_placeholders`.
- `EngineCore`'s deferred path passes the deferred batch's request ids to
  `take_draft_token_ids`, threaded through the executors, worker, and V2 model
  runner. `DraftTokensHandler` keeps a per-request host copy of proposed drafts
  (`get_draft_tokens_for`) and prunes it when a request finishes. Reading the
  host copy matters: copying `req_states.draft_tokens` from GPU inside the RPC
  syncs the current stream, which waits for the current step's forward (and PP
  handoff) and serializes the two stages; host lookup keeps the stages
  overlapped.

Measured on TP4xPP2 (`22,18`, gmu 0.94, MTP k=2, IPC handoff on, short
42-token prompt / 128 generated, c=1/2/4):

| arm | c=1 decode tok/s | c=2 aggregate | c=4 aggregate | c=4 per stream |
|---|---:|---:|---:|---:|
| before fix | 103-110 | 127-140 | 111-116 | 29-32 |
| after fix | 103-110 | 130-136 | **200-206** | 54-63 |

c=4 acceptance is back to ~1.2 draft tokens accepted per draft step (139-141 of
232 at 64 generated tokens) and the pipeline stages overlap again (c=4 step
cadence ~16 ms, not the ~30 ms serialized sum seen with a GPU-sync draft read).
c=1/c=2 are unchanged within noise; long-prompt c4 remains limited by the
mixed-prefill window (~59-66 aggregate, ~5 s TTFT). Verified: coherent chat,
5/5 needle recall at 3,495 tokens, 49,033-token prompt OK, and an auto
tool-choice request returns one well-formed tool call.

## Higher concurrency: max-num-seqs 8, phase balancing, and a mixed-window livelock

With `--max-num-seqs 8` (was 4) and balanced phase packing beyond
`pack * pp_size`, TP4xPP2 short-prompt (44 tokens / 128 generated) aggregate
decode at c=4/6/8 is:

| concurrency | aggregate tok/s | per stream | max TTFT |
|---|---:|---:|---:|
| c=4 | 206-213 | 55-66 | 1.5-2.1 s |
| c=6 | 246-261 | 41-55 | 2.2-2.3 s |
| c=8 | 254-264 | 38-47 | 3.0-3.1 s |

c=1/c=2 are unchanged within noise (106-110 / 134-136 tok/s). KV capacity is
3,473,152 tokens (3.31x at 1M), -0.8 % versus max-num-seqs 4 from the larger
max-num-reqs buffers; the IPC handoff forward slot grows to 442,368 B
(`max_forward_tokens` 8 * 3 = 24). Long-prompt c=8 with only 64 generated
tokens is prefill-window dominated (~97 aggregate, 7.0 s max TTFT): TTFT
exceeds the decode duration, so that `agg_decode` (first token to last token
across requests) is not a decode rate. With 384 generated tokens so that all 8
are decoding together, the steady all-decode window after all prefills
complete (9.22-17.03 s) is **301 tok/s aggregate / 37.7 tok/s per stream**
(1154-token prompts; 35-41 per request); all-8 decode at this context is
realistic (8 x 1154 is ~0.3 % of the 3.47M KV, while 8 x 1M would not fit the
3.31x capacity; 8 x <=400k does).

Two scheduler fixes were needed for this:

- **Mixed-window livelock when the running set is full.** With
  `VLLM_GFX906_MIXED_WINDOWS=1`, a newly waiting request while only decode
  requests are running selects a prefill window (`_prefill_ready` included
  `len(waiting) > 0`). If `max_num_seqs` (or KV capacity) prevents admitting
  the waiting request, the prefill window skips the running decode requests,
  schedules 0 tokens, and `_mw_work` only advances on non-empty steps, so the
  scheduler stays in prefill mode forever emitting 0.05 ms empty steps
  (observed 563k empty steps with 4 running / 2 waiting and GPU idle).
  `_mixed_window_prefill_stalled` now falls back to decode after an empty
  prefill window when only decode requests are running. With max-num-seqs 8,
  c=10 (2 queued behind the 8 slots) completes in ~4 s without hanging.
- **Phase packing beyond capacity.** `_gf_assign_phases` chose the *most*
  loaded phase when all phases were at `pack`, so c=8 with `PP_PHASE_PACK=2`
  stacked 6+2; it now balances the overflow (c=6 -> 3+3, c=8 -> 4+4) while
  preserving the fill-to-pack behaviour at c=2/3/4.

## Pipeline partition: `22,18` balances the two stages

With the default partition the 40 target layers split evenly (20/20), but the
last stage also carries the MTP drafter's sparse-attention KV layer and its
weights, so PP0 sat at 23.0 GiB used against 27.1 GiB on PP1 at idle and the
engine's `min(num_blocks)` was set by PP1. Sweeping `VLLM_PP_LAYER_PARTITION`
(TP4xPP2, gmu 0.85, 1M max-model-len, block 256, same boot):

| partition | weights PP0/PP1 (GiB) | KV capacity (tokens) | concurrency at 1M |
|---|---|---|---|
| 20,20 (default) | 7.77 / 8.61 | 2,878,228 | 2.74x |
| 21,19 | 8.16 / 8.22 | 2,963,145 | 2.83x |
| 22,18 | 8.13 / 8.25 | 2,968,245 | 2.83x |
| 23,17 | 8.69 / 7.69 | 2,890,469 | 2.76x |
| 25,15 | 9.60 / 6.78 | 2,722,421 | 2.60x |
| 27,13 | 10.08 / 6.30 | 2,478,127 | 2.36x |
| 29,11 | 10.97 / 5.41 | 2,056,096 | 1.96x |

`22,18` is the peak: it moves three GDP layers to PP0 without crossing a
sparse-attention block boundary (block 22 is the 5th sparse layer, so 23,17
gives PP0 both more layers and a more expensive KV block and drops back down).
At 22,18 the two stages are balanced in both weights (consumed 10.47 vs 10.45
GiB, of which 8.13 / 8.25 GiB loaded) and KV (16.07 vs 16.04 GiB), and the last
stage's 18 layers offset its lm_head/drafter work. The gain is modest: +3.1 %
KV tokens (2,878,228 -> 2,968,245), 2.74x -> 2.83x concurrency at 1M. `RUN_MISTRAL.sh`
now defaults to `VLLM_PP_LAYER_PARTITION=${VLLM_PP_LAYER_PARTITION:-22,18}`.
Served check at 22,18: 49,034-token prompt OK, 3995-token 5-needle recall 5/5,
single-stream decode span ~11.5 ms median (84.5 tok/s client, 204 tokens), in
line with the earlier TP4xPP2 spans.

## Pipeline stage handoff: IPC pull ring for decode-sized batches

Measuring the TP4xPP2 boundary (addendum 14 in
`FINDING-20261219-mistral-large5-gfx906-served.md`) showed it cost ~0.77 ms per
active decode step on the forward path (0.175 ms gloo metadata + slice p2p +
receiver TP all-gather) and ~0.75 ms on the reverse path (three tiny NCCL
broadcasts for sampled tokens, sampled/rejected counts and draft tokens), out of
a 19.8 ms active-step cycle. The forward hidden state is `[tokens, 9216]` fp16
from the three wide-residual streams; at decode sizes (<= 12 tokens) one batch
is ~18-221 KiB, which fits the peer-pull regime rather than a collective.

The handoff is now a runtime-selected IPC pull ring (`vllm/v1/worker/gpu/pp_handoff.py`
and `csrc/pp_handoff.cu`, registered as `_C_custom_ar.pp_handoff_*`):

- each PP pair allocates a small ring of 4 **uncached** payload slots (a cached
  peer allocation read back zeros across this PCIe link even after a
  system-scope release, the same fabric rule the pull all-reduce follows) and a
  tiny uncached signal buffer, exchanges IPC handles over the PP CPU (gloo)
  group at model load, and checks that both sides mapped every handle before
  enabling;
- producer writes into its own slot and publishes a 1-based sequence number
  with `__threadfence_system()` + system-scope release; consumer acquire-polls
  the peer's signal word and copies straight out of the peer slot;
- **forward**: stage 0 publishes the `hidden_states` intermediate tensor; stage
  1 pulls directly into the persistent `self.intermediate_tensors` buffer its
  forward graph reads (no gloo metadata, no TP all-gather, no extra copy);
- **reverse**: the last stage packs sampled tokens + `num_sampled` /
  `num_rejected` + draft tokens into one slot and one sequence publication;
  stage 0 pulls them on its broadcast stream into the same `PendingRecv`
  buffers as before;
- selection is per scheduler output: only a single-`hidden_states` V2 runner,
  ROCm, 2-stage PP, with `0 < total_num_scheduled_tokens <= max_num_reqs *
  decode_query_len` (12 here) uses the ring. Larger prefill chunks and any
  unsupported setup keep the existing gloo/RCCL tensor-dict or NCCL-broadcast
  path, and the pair agrees before enabling so both stages always take the same
  branch. `VLLM_GFX906_PP_IPC=0` disables the feature as an escape hatch.

Verified on 8x MI50 (`tests/gfx906_pp_handoff.py`, 2-rank gate: 120 forward +
reverse iterations plus empty-draft case, 0 failures; interleaved both
directions ~134-145 us/round host+sync, against 1.52 ms for the old primitives
and 26-33 us for a bare peer copy). Served A/B on the 22,18 / gmu 0.94 / TP4xPP2
/ MTP k=2 config, c=1 chat streaming 256 tokens, temp 0, `ignore_eos`, four
distinct prompts: per-request decode median **96.0 tok/s** with the handoff
(two boots: 95.9-96.0) vs **89.6 tok/s** disabled (**+7.1%**; matches the ~1.5 ms
boundary being ~7.5% of the active-step cycle). KV cache cost is 255 tokens
(3,500,438 vs 3,500,693, -0.007%). Correctness witness: coherent chat answers,
5/5 needle recall at 3,495 tokens, 49,034-token prefill still OK (prefill keeps
the old path). No math changes; the handoff only moves unmodified tensors.

## Long prefill: the dense indexer logits buffer is grown, not re-allocated

At `gmu 0.85` a prompt longer than ~49k tokens OOMed on a 384 MiB allocation,
and a ~59k prompt at `gmu 0.9` on 464 MiB — even though the KV budget was sized
to the device. Both are the sparse indexer's prefill logits matrix in
`fp8_mqa_logits_tiled`:

    out = torch.full((M, N), -inf, fp32)   # M = 2048 query tokens, N = context

`2048 * 49152 * 4 = 384 MiB` and `2048 * 59392 * 4 = 464 MiB`. The chunker caps
a single buffer at `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (512), but with chunked
prefill the context N grows by the chunk size every step, so each chunk's
buffer is a new, larger size. PyTorch's caching allocator keeps one segment per
size and cannot reuse a smaller freed block for a larger request, so reserved
memory accumulates as `16 MiB * K(K+1)/2` — measured exactly: +2.9 GiB after a
fresh 36.6k-token prompt (18 chunks), a further +0.6 GiB at 40.3k (chunks 19-20),
4.7 GiB at 49k, none of which the short-context `profile_run` ever sees (its
`peak_activation_memory` is 0.64-0.69 GiB).

Fix: the logits matrix and its fp16 K copy are now served from a per-device
grow-once scratch (`_prefill_scratch`): the buffer is sliced for each chunk and
only replaced (with an `empty_cache()` before growing) when a larger one is
needed. Peak stays at the largest chunk only. Verified: 49,033- and 60,009-token
prompts now complete (previously OOM at 49,152), VRAM grows by ~0.75 GiB for a
60k prompt instead of accumulating per chunk, and a 5-needle recall at 3495
tokens still returns 5/5. Not PP-specific: the TP8 OOM was the same buffer, so a
PP partition change would not fix it (PP0/PP1 balancing is a separate capacity
item — the last stage carries the MTP drafter's own sparse-attention KV layer,
~3.1 GiB, plus 0.84 GiB of weights).

## Images: the last vision block must run in float32 under fp16 serving

`--dtype float16` (the only fast precision on gfx906) makes the Mistral Large 5
vision tower overflow at its final transformer block. Measured on real 256x256
images with the fp32 reference: layer 29 reaches max |gate_up| 3.4e2,
|activation| 1.4e4 and |down_proj| 8.8e4 against fp16's 65504 ceiling, while
layers 0-28 stay under ~800. The burst is present in fp32 too, so it is the
checkpoint's own outlier structure and not a kernel bug. In fp16 the inf
propagates into the pre-projector RMSNorm, the image embeddings become NaN, and
the model emits degenerate loops ("ente", then token 0 = `<unk>`, which the
Mistral tool grammar rejects -> HTTP 500 / EngineDeadError). Uniform images
(black/red/blue) stay below the ceiling, which is why only some screenshots
tripped it.

Fix: when the tower dtype is float16, the last vision block and the
pre-projector norm are cast to float32; the normalized features are cast back
to the model dtype right after the norm. Layers 0-28 stay fp16 and keep the
gfx906 ViT flash-attention path; the fp32 last block's attention falls back to
SDPA through a dtype guard in `MMEncoderAttention._forward_gfx906_fa`. Cost:
+0.02 GiB/rank, KV cache 997,407 -> 995,391 tokens (~0.2 %).

Verified: red/blue/green/white probes, "thick red square outline on a white
background, with a solid blue circle centered inside it", OCR of "HELLO 2026",
and a long-context `describe_image` tool call. Note the upstream vLLM
Mistral-native complex RoPE is correct for this checkpoint; HF's current
transformers Pixtral rope (rotary-half split) is a different convention and
degrades image understanding when applied to Mistral-native weights.

## The indexer K cache layout: flat, not 16x16 preshuffled

The gfx906 paged indexer-logits path derived its cache layout from the block
size:

```python
use_preshuffle = (block_size > 1) if preshuffle is None else bool(preshuffle)
```

That default was written for GLM-5.3-Flash, whose `kpool_compress` writer stores
the indexer K cache in a 16x16 SHUFFLE layout (DeepSeek-V3.2's
`indexer_k_quant_and_cache_triton` does the same). Mistral Large 5's fp8 indexer
cache is written **flat** (token-major `token*128 + dim`, scales in a per-block
tail) by `_fp8_quant_and_cache_write`, so with `--block-size 256` every
decode/prefill score was read through the wrong addressing: the logits differ
from the true ones by O(the logits themselves), and the top-2048 selection
becomes a random subset of the context.

Why it hid so long: `dsa.topk = 2048`. Below 2048 tokens of context the top-k
keeps every token, so a scrambled score changes the *order* but not the
*set*, and short prompts behave normally. Above 2048 the model attends to a
random 2048 of the context. Measured on the live server with a needle prompt:

| prompt tokens | answer to "what is the vault access code?" |
|---:|---|
| 496 (before) | `ZEBRA-7391-QUARTZ` |
| 5648 (before) | `ZEBRA-QUARTZ` -- digits lost |
| 5648 (after) | `ZEBRA-7391-QUARTZ` |

The fix makes the layout a property of the cache writer rather than of block
size: `MistralIndexerCache.indexer_cache_preshuffled = False`; `SparseAttnIndexer`
reads it (`getattr(..., True)` keeps GLM/DeepSeek preshuffled) and passes it
through `rocm_aiter_sparse_attn_indexer` to both the prefill gather
(`cache_layout="NORMAL"`) and `rocm_fp8_paged_mqa_logits` / 
`fp8_paged_mqa_logits_tiled(preshuffle=...)`. The HIP backend log line now
reports `preshuffle=` so a boot log records which layout was assumed.
`tests/gfx906_paged_mqa_preshuffle.py` gates the wiring.

## The DSA top-k is already capped at the sequence length

A natural-looking lever is to cap the sparse indexer's top-k at
`min(dsa.topk, kv_len)` -- a checkpoint's `topk: 2048` is a cap, not a
requirement. Measured before changing anything, it is **already implemented in
three places**, so there is nothing to win:

- the sparse-MQA kernel takes a `HAS_TOPK_LENGTH` per-row length and starts from
  `eff_topk = min(topk_length[row], index_topk)`; `valid_counts` (the count of
  non-`-1` indices, produced by the fused convert kernel) feeds it. Isolation
  bench, 3 query rows x 16 heads, 4096-row cache: 181.7 us/call with the cap
  off (2048 slots) against 118.8 us with it on at 300 valid rows, and 31.1 us
  with no valid rows at all.
- the gfx906 radix top-k scans `[row_start, row_end)` with `row_end` = the
  sequence length, so a short row costs a short scan. That is also why moving
  the decode indexer to it was worth 1.2 ms (the sampler fallback it replaced
  scanned a different extent).
- the indexer-logits grid is launched over `cdiv(max_model_len, page)` but each
  program early-exits when its page starts past the row's context, so bounding
  the grid is worth nothing: 36.0 us/call at a 1024-program grid, 35.3 us at a
  16-program grid, same context.

Consequently the earlier observation that ms/step is flat in context (24.87 at a
32-token prompt, 24.88 at 873) is *not* evidence of padded work -- it is what a
correctly length-bounded stack looks like in that range. The one residual
inefficiency is that `num_splits` is derived from `index_topk` rather than the
batch's real length (118.8 -> 102.4 us/call at 8 splits instead of 16), which is
under 1 % of a step and costs a host-side length decision, so it is parked.

What remains in the sparse stack is the kernel itself: 4.77 ms/step of the 7.42
measured for all eight DSA layers, in Mistral's own Triton split+merge. GLM's
HIP `mla_sparse_paged_decode_gfx906_v2` cannot serve it (it requires
`head_dim 512/576` over fp16 `[K|V]` rows; this model is 256-dim over 528-byte
`fp8_ds_mla` rows). A HIP kernel for that shape is the next real item.

## Dense dispatch coverage (GEMV family and the router GEMM)

Two gaps left dense work on generic kernels, both visible as node classes in a
captured decode graph:

- The M<=4 GEMV family (`dense_gemv_m4_gfx906`) used to require `K` divisible
  by `kchunk` (512/1024/2048/4096), so shapes whose K is not a multiple of 512
  fell to `triton_matmul`: the routed up-projection (`K=768`, one per MoE layer)
  and the GDP `o_proj` (`K=384`, one per linear-attention layer). Only `K % 8`
  is needed — a lane owns 8 contiguous halves, so its slice is either fully
  inside the row or fully outside it — and the kernels now mask the lanes past
  K. 3072x768 26.0 → 11.0 us and 3072x384 14.2 → 8.0 us at M=4; the decode graph
  drops from 1386 to 1198 nodes and every `triton_matmul` node disappears.
- `GateLinear` produces fp32 router logits from an fp16 weight with
  `out_dtype=float32`, which used to reach hipBLAS `F.linear` (30.5 us at
  `[512, 3072]`) or, for a single row, `torch.mv` (45.7 us). A gfx906 tier now
  routes those shapes to `dense_gemv_f32_m_gfx906`, which accumulates in fp32:
  11.7 us and 7.5 us. This model's checkpoint stores router weights in BF16, so
  the fp16 weight it is served with is not a precision loss.

Served, TP4 + windows, MTP k=2, steady-state per-request decode: c=1 73.3 →
80.6 tok/s (+10 %), c=2 aggregate 109.7 → 127.5 (+16 %), c=4 170.6 → 180.2
(+6 %), 1765-token prompt c=1 decode 65.0 → 76.9 (+18 %).

## Collectives

`CrossDeviceReduce`'s pull kernels (the gfx906 default,
`VLLM_CUSTOM_ALLREDUCE_ALGO=2stage_pull_fused`) take the local input pointer
rather than a `RankData*`: a pull kernel only ever reads its own payload, so the
pull path now skips IPC buffer lookup and graph-buffer registration entirely.
On this TP4 PCIe mesh an all-reduce costs ~2.7 ms/step (~11 % of the step) and
the decode graph contains 100 of them; fusing the per-block routed and shared
expert reductions is the obvious next step.

## Performance characteristics

- Served at concurrency 1 with temperature 0: 128 generated tokens in
  2.25–2.64 s, 256 in 4.51 s (~57 tok/s), TTFT 0.55 s, and 1.0–1.35 accepted
  drafts per step at k=3.
- A decode step is ~24.7 ms of device span at batch 1 with the timers on
  (`VLLM_GFX906_STEP_TIMER=1 VLLM_GFX906_STEP_SPLIT=1`). Measured step-span
  medians drift ~20 % between identical boots at this sample count; prefer the
  per-subsystem event spans (drafter, sample) or client-side TPOT for
  comparisons.
- The captured decode graph is 1346 kernel nodes and 36 distinct kernels, of
  which 389 nodes (29 %) are copies and fills — the largest visible remaining
  inefficiency besides the collectives.
- The sparse-MQA Triton kernel costs ~61 µs/token at k=2048 (M=1) and 120 µs
  for M=4. The indexer's decode path uses the capture-safe Triton paged-logits
  kernel plus the native top-k (4 µs at k=2048 against 135 µs for the generic
  `top_k_per_row_decode`).

## Caveats

- Numerics were checked against float64 references for the new kernels only
  (FP8 quant/scale, fused gates, wide residual, MXFP4 MoE); no quality gate has
  been run for this model. Treat the kernel-level agreement as a correctness
  check, not as a model-quality claim.
- The mixed-batch paths (prefill and decode in one step, DCP) are not exercised
  by the tested launcher; `SparseMQAImpl` supports DCP, but the sparse path was
  measured only with plain TP4.
- The indexer's prefill workspace and the sparse-MQA prefill chunking follow
  `sparse_mla_prefill_workspace_factor`; small values change which requests take
  the FP8 kernel versus the dequantized workspace and therefore prefill latency.
