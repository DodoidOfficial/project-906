# Diagnostics and profiling switches

All diagnostic instrumentation in this fork is opt-in and designed to have no
effect when the corresponding environment variables are unset.

## Step timing and host timing

- `VLLM_GFX906_STEP_TIMER=1` — enable the per-region step timer
  (`vllm/gfx906_step_timer.py`). Reports host step wall, device span and
  per-region device spans at INFO.
  - `VLLM_GFX906_STEP_TIMER_SYNC=1` — synchronize the device at the end of each
    timed step so wall includes GPU completion (measurement mode only; destroys
    host/GPU overlap).
  - `VLLM_GFX906_STEP_TIMER_EVERY=N` — report every N steps (default 100).
  - `VLLM_GFX906_STEP_TIMER_SECONDS=S` — also report every S seconds (default 15).
  - `VLLM_GFX906_STEP_TIMER_SPAN=0` — disable device-event spans.
- `VLLM_GFX906_HOST_TIMER=1` — enable the EngineCore host-region timer
  (`vllm/gfx906_host_timer.py`): schedule, exec_submit, wait_model,
  update_from_output, etc.

## Scheduler / PP skew logging

- `VLLM_GFX906_SKEW_LOG_DIR=/path/to/dir` — write JSONL records of scheduler
  batches (mode, request ids, token counts, prefill/decode phase, per-request
  next-decode step) and worker PP timing (`wait_prev_send`, `irecv`, `model`,
  `isend`, sampled-token broadcast/receive).
- `VLLM_GFX906_SKEW_TAG=name` — filename prefix for the above logs
  (default `run`).
- `VLLM_GFX906_DCP_DIRECT_LOG=1` — print a fast-path/fallback census for the
  gfx906 DCP direct exchange at process exit.

## Quantization / kernel logging

- `W4A8_LOG=1` — first-call log from the legacy W4A8 dense op.
- `W4A8_SINGLE_LOG=1` — first-call log from the single-layout W4A8 dense op
  (`w4a8_single_gemm_gfx906.cu`) including M/N/K.
- `VLLM_GFX906_W4A8_DEBUG=1` — Python load-time W4A8 quantizer diagnostic
  prints for the first candidate linears.
- `VLLM_GFX906_W8_TEST` / `VLLM_GFX906_W8_DEBUG=1` — experimental W8A16
  load-time quantization test hooks (not used in production).

## Other useful logs

- `VLLM_GFX906_SPARSE_PREFILL_SHAPE_LOG=1` — sparse prefill shape/timing log.
- `VLLM_GFX906_MEM_ATTRIB=<path>` — allocator attribution timeline.
- `VLLM_GFX906_ATT=1` / `GFX906_HIP_TRACE_FILE=<path>` — optional HIP/ATT
  kernel census tooling (see `docs/gfx906/` findings for scope and caveats:
  ATT/rocprofv3 coverage on this stack is limited and not a performance verdict
  by itself).

## Developer tools

Reusable gfx906 diagnostic and offline analysis tools (HIP host tracer, captured-graph
probes, ATT collector, clock/PCIe samplers, capacity models, gate runner) are
documented in [`tools.md`](tools.md).
