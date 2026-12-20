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
- **Topology (current serving recipe):** TP=4 × PP=2 on eight GPUs, pipeline
  layer partition `22,18`, MTP `num_speculative_tokens=2`,
  `--max-model-len 1048576`, block size 256, `--max-num-batched-tokens 2048`,
  `--max-num-seqs 8`, `--long-prefill-token-threshold 512`,
  `--gpu-memory-utilization 0.94`, `--skip-mm-profiling`,
  `FULL_DECODE_ONLY` graphs, mixed prefill/decode windows, PP phase packing 2,
  and the IPC pull handoff on decode-sized steps. Cold boot is ~100–120 s;
  15.2 GiB of weights per rank; the engine reports **3,473,152 KV tokens**
  (3.31× concurrency at 1M).
- Four-GPU TP4 and eight-GPU TP8 were measured for comparison: TP4 at
  `--max-model-len 262144` reports ~513k–584k KV tokens (2.0–2.3×), TP8 at
  `--max-model-len 262144` with gmu 0.94 reports 2,031,616 tokens (7.75×).
  TP4×PP2 is the recommended topology for 1M context and concurrency.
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

The model-agnostic scheduler mechanisms (read from the environment in
`v1/core/sched/scheduler.py`) used by the tested recipe:

- `VLLM_GFX906_MIXED_WINDOWS=1` (`VLLM_GFX906_MIXED_PREFILL_MS=700`,
  `VLLM_GFX906_MIXED_DECODE_MS=1000`, `VLLM_GFX906_MIXED_WAIT_PRIORITY_MS=50`)
  plus `--long-prefill-token-threshold 512`: coarse prefill/decode windows keep
  a chunked prefill from stalling decode, and a newly waiting request can cut a
  decode window short after the wait-priority slice. A prefill window that
  cannot schedule any work (for example waiting requests blocked by
  `--max-num-seqs` or KV capacity while only decode requests are running) now
  falls back to decode instead of stalling in an empty prefill-mode loop.
- `VLLM_GFX906_PP_PHASE_PACK=2` (with `pipeline_parallel_size > 1`): assigns
  decode requests to PP phases so consecutive steps carry disjoint phase
  batches. At c=2 both requests share one phase (two requests per active step,
  empty steps between); at c=4 the phases hold 2+2; at c>4 the overflow is
  balanced across phases (c=6 -> 3+3, c=8 -> 4+4). This gives the pipeline
  stages independent work instead of one batch everyone waits on.
- `VLLM_CUSTOM_ALLREDUCE_2SHOT_MAX_BYTES=1048576` raises the pull all-reduce
  two-shot payload ceiling from 128 KiB so decode-batch wide-residual
  all-reduces (216 KiB at 12 tokens, 432 KiB at 24 tokens) stay on the pull
  kernel.
- `VLLM_GFX906_MQA_LOGITS_TUNE=1` was tested and showed no clear prefill gain;
  it is not set.

Current TP4×PP2 serving measurements (`22,18`, gmu 0.94, MTP k=2, IPC handoff,
`--max-num-seqs 8`, phase pack 2; streaming chat, temperature 0, `ignore_eos`;
short prompt 44 tokens / 128 generated):

| concurrency | aggregate tok/s | per stream tok/s | max TTFT |
|---|---:|---:|---:|
| c=1 | 103–110 | 103–110 | 0.5 s |
| c=2 | 130–136 | 65–77 | ~0.9 s |
| c=4 | 200–213 | 55–66 | 1.5–2.1 s |
| c=6 | 246–261 | 41–55 | 2.2–2.3 s |
| c=8 | 254–264 | 38–47 | 3.0–3.1 s |

`aggregate` uses `sum(gen) / (max_last_first_token - min_first_token)` across
requests, which includes the TTFT/prefill stagger; per-stream sums in the pure
all-decode phase are higher (about 300–350 tok/s at c=8). Earlier comparisons on
TP4 (4 GPUs) and TP8 (8 GPUs, no PP) with windows measured c=1 ~68–73, c=2
~110–129 and c=4 ~171 (TP4) / ~189–197 (TP8) aggregate with older code before
the dense-dispatch, indexer, IPC, and async-draft fixes; on the same final code
TP8 measured c=1 122–125, c=2 174, c=4 206–210 aggregate at 262k with
2,031,616 KV tokens.

Long-prompt behaviour: with 1161-token prompts and only 64 generated tokens the
reported 97 tok/s aggregate for c=8 was prefill/TTFT-skew dominated — TTFT was
4–7 s versus ~1.6 s of decode, so no window had all 8 requests decoding. With
384 generated tokens (8 unique 1154-token prompts, all 8 decoding after
9.22 s) the steady all-decode window 9.22–17.03 s carried 2353 tokens:
**301 tok/s aggregate, 37.7 tok/s per stream** (35–41 per request). All-8
decode at this context is realistic: 8 × 1154 tokens is ~0.3 % of the 3.47M KV;
8 × 1M would not fit the 3.31× capacity, while 8 × ≤400k does.

## Pipeline parallelism

TP4×PP2 (8 GPUs) serves this model including the MTP drafter, and is the
topology used for the 1M-context / capacity configuration. Each stage allocates
KV for its own layers only; the layer partition `22,18` balances the two stages
(see the partition table below), the IPC pull handoff removes the decode-sized
inter-stage tensor-dict/gather cost, and phase packing fills the pipeline. The
drafter runs where sampling happens (the last stage), which does not hold the
target's input embedding, so each stage that builds a drafter loads
`tok_embeddings.weight` itself (`has_own_embed_tokens` is True when
`pp_size > 1`); that table is TP-sharded, so a TP4 stage pays ~400 MiB, and on
a single stage the drafter still shares the target's table and duplicates
nothing.

With those changes TP4×PP2 is no longer only a capacity choice: at short-prompt
c=4 it reaches 200–213 aggregate tok/s versus 206–210 measured for TP8 (same
code, 262144, gmu 0.94) while keeping 3.47M KV tokens (3.31× at 1M). TP8 still
has lower single-stream latency at ≤262k (122–125 vs 103–110 tok/s at c=1).
Earlier (pre-IPC/pre-phase-pack) measurements had PP2 slower end to end
(49.9/45–60/68 tok/s at c=1/2/4 against 55/72–78/104–113 for TP4 on four GPUs);
those numbers predate the scheduler and handoff fixes above and are kept only as
the pre-fix baseline.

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

With the even default partition the 40 target layers split 20/20, but the last
stage also carries the MTP drafter's sparse-attention KV layer and its weights,
so PP0 sat at 23.0 GiB used against 27.1 GiB on PP1 at idle and the engine's
`min(num_blocks)` was set by PP1. Sweeping `VLLM_PP_LAYER_PARTITION`
(TP4×PP2, gmu 0.85, 1M max-model-len, block 256, one boot per arm):

| partition | weights PP0/PP1 (GiB) | KV capacity (tokens) | concurrency at 1M |
|---|---|---|---:|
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
stage's 18 layers offset its lm_head/drafter work. The gain at gmu 0.85 was
+3.1 % KV tokens (2,878,228 -> 2,968,245; 2.74x -> 2.83x at 1M). At gmu 0.94
and `--max-num-seqs 4` the same partition reports 3,500,438 tokens; at the
current `--max-num-seqs 8` it reports 3,473,152 tokens (3.31× at 1M). The
tested launcher pins `VLLM_PP_LAYER_PARTITION=22,18`. Served checks at 22,18:
49,034-token prompt OK, 5/5 needle recall at 3,495 tokens, and single-stream
decode in line with the TP4×PP2 span measurements.

## Pipeline stage handoff: IPC pull ring for decode-sized batches

Measuring the TP4×PP2 boundary showed it cost ~0.77 ms per active decode step
on the forward path (0.175 ms gloo metadata + slice p2p + receiver TP
all-gather) and ~0.75 ms on the reverse path (three tiny NCCL broadcasts for
sampled tokens, sampled/rejected counts and draft tokens), out of a 19.8 ms
active-step cycle. The forward hidden state is `[tokens, 9216]` fp16 from the
three wide-residual streams; at decode sizes (up to 24 tokens with
`max_num_reqs=8` and decode width 3) one batch is ~18–442 KiB, which fits the
peer-pull regime rather than a collective.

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
  decode_query_len` (24 here at `max_num_reqs=8`) uses the ring. Larger prefill
  chunks and any
  unsupported setup keep the existing gloo/RCCL tensor-dict or NCCL-broadcast
  path, and the pair agrees before enabling so both stages always take the same
  branch. `VLLM_GFX906_PP_IPC=0` disables the feature as an escape hatch.

Verified on 8× MI50 (`tests/gfx906_pp_handoff.py`, 2-rank gate: 120 forward +
reverse iterations plus empty-draft case, 0 failures; interleaved both
directions ~134–145 µs/round host+sync, against 1.52 ms for the old primitives
and 26–33 µs for a bare peer copy). Served A/B on the 22,18 / gmu 0.94 / TP4×PP2
/ MTP k=2 config, c=1 chat streaming 256 tokens, temp 0, `ignore_eos`, four
distinct prompts: per-request decode median **96.0 tok/s** with the handoff
(two boots: 95.9–96.0) vs **89.6 tok/s** disabled (**+7.1 %**; matches the
~1.5 ms boundary being ~7.5 % of the active-step cycle). At `max_num_seqs 4`
the KV cache cost was 255 tokens (3,500,438 vs 3,500,693, −0.007 %). Correctness
witness: coherent chat answers, 5/5 needle recall at 3,495 tokens,
49,034-token prefill still OK (prefill keeps the old path). No math changes;
the handoff only moves unmodified tensors. The handoff slot scales with
`max_num_reqs`; at `--max-num-seqs 8` it is 442,368 B for 24 max tokens.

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
pull path skips IPC buffer lookup and graph-buffer registration entirely. The
tested recipe raises the two-shot payload ceiling to 1 MiB so decode-batch
wide-residual all-reduces stay on the pull path. A same-boot served A/B with
every accepted collective replaced by a clone (`VLLM_GFX906_ABLATE=no_rccl`) did
not move the single-stream device span (23.22 → 23.25 ms); the earlier
"2.7 ms/step" was from two different boots and is inside the box's cross-boot
drift. Fusing the per-block routed and shared expert reductions is still a
possible future direction.

## Performance characteristics

- **Serving config:** TP4×PP2, partition 22,18, gmu 0.94, MTP k=2,
  `--max-num-seqs 8`, max-model-len 1048576, block 256, mixed windows, phase
  pack 2, IPC handoff. KV cache: 3,473,152 tokens (3.31× at 1M).
- **Short-prompt decode (44 prompt / 128 generated, temp 0, `ignore_eos`):**
  c=1 103–110 tok/s; c=2 130–136 aggregate; c=4 200–213; c=6 246–261;
  c=8 254–264 (per-stream 38–66 depending on concurrency, max TTFT 0.5–3.1 s).
  `aggregate` includes the TTFT/prefill stagger; pure all-decode sum of streams
  is higher.
- **Long-prompt steady decode:** 8 concurrent 1154-token prompts / 384
  generated: all 8 decoding after ~9.2 s; steady window 9.22–17.03 s carried
  2,353 tokens → 301 tok/s aggregate, 37.7 tok/s per stream (35–41 per request).
  Single-stream decode rate is independent of short context depth over the
  measured range; the earlier flat ms/step curve is not padded work (DSA top-k
  is length-capped).
- **Graph and kernel budget:** after the dense-dispatch fixes the decode graph
  is 1198 kernel nodes (down from 1386; no `triton_matmul` or rocBLAS nodes).
  Served ablation on TP4 at k=2 divided the 19.39 ms step into sparse DSA
  ~7.4 ms (its MQA kernel ~4.77 ms), MoE ~5.5 ms (routed expert kernels 2.07;
  rest is router/top-k/shared-expert/epilogue), GDP ~5.5 ms, dense MLP ~0.4 ms.
  The next large levers are kernel work (a HIP sparse-MQA kernel for Mistral's
  256-dim `fp8_ds_mla` rows, MoE non-expert fusion, GDP mixer fusion), not
  configuration.

## Caveats

- Numerics were checked against float64 references for the new kernels (FP8
  quant/scale, fused gates, wide residual, MXFP4 MoE), by the image text/vision
  probes, and by tool-calling/needle-recall checks; **no formal quality gate
  (PPL / benchmark suite) has been run for this model yet.** Treat the
  kernel-level agreement as a correctness check, not a model-quality claim.
- `VLLM_GFX906_W4A8_TEST` and other lossy activation quantization paths remain
  opt-in and are not validated for this model.
- DCP is not used in the tested recipe; `SparseMQAImpl` supports DCP, but the
  sparse path and the recommended serviced configuration were measured without
  DCP.
- The indexer's prefill workspace and sparse-MQA prefill chunking follow
  `sparse_mla_prefill_workspace_factor`; small values change which requests take
  the FP8 kernel versus the dequantized workspace and therefore prefill latency.
