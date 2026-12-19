#include "core/registration.h"
#include "rocm/ops.h"

// Note on op signatures:
// The X_meta signatures are for the meta functions corresponding to op X.
// They must be kept in sync with the signature for X. Generally, only
// functions that return Tensors require a meta function.
//
// See the following links for detailed docs on op registration and function
// schemas.
// https://docs.google.com/document/d/1_W62p8WJOQQUzPsJYa7s701JXt0qf2OfLub2sbkHOaU/edit#heading=h.ptttacy8y1u9
// https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#annotations

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, rocm_ops) {
  // vLLM custom ops for rocm

// skinny_gemms.cu (LLMM1/wvSplitK/wvSplitKrc/wvSplitKQ) is excluded on gfx1250
// (gfx9/gfx11 ISA, unsupported there); skip these registrations to avoid
// undefined symbols. vLLM uses default/Triton GEMM for these ops on gfx1250.
#ifndef VLLM_SKIP_SKINNY_GEMMS
  // Custom gemm op for matrix-vector multiplication
  rocm_ops.def(
      "LLMM1(Tensor in_a, Tensor in_b, int rows_per_block) -> "
      "Tensor");
  rocm_ops.impl("LLMM1", torch::kCUDA, &LLMM1);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitK(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitK", torch::kCUDA, &wvSplitK);

  // W4A16 grouped skinny GEMM: packed int4 weights, per-group scales,
  // optional zero points [M/8, K/group_size] int32 for asymmetric
  // quantization
  rocm_ops.def(
      "wvSplitK_int4_g(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_zero_points, Tensor? in_bias, int CuCount, "
      "int group_size) -> Tensor");
  rocm_ops.impl("wvSplitK_int4_g", torch::kCUDA, &wvSplitK_int4_g);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitKrc(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitKrc", torch::kCUDA, &wvSplitKrc);

  // wvSplitK for fp8
  rocm_ops.def(
      "wvSplitKQ(Tensor in_a, Tensor in_b, Tensor? in_bias, Tensor! out_c, "
      "Tensor scale_a, "
      "          Tensor scale_b, int CuCount) -> ()");
  rocm_ops.impl("wvSplitKQ", torch::kCUDA, &wvSplitKQ);
#endif  // VLLM_SKIP_SKINNY_GEMMS

#ifdef VLLM_ROCM_GFX1100
  // W4A16 GPTQ kernels for AMD RDNA3 (gfx1100).
  rocm_ops.def(
      "gptq_gemm_rdna3(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3", torch::kCUDA, &gptq_gemm_rdna3);

  rocm_ops.def(
      "gptq_gemm_rdna3_wmma(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3_wmma", torch::kCUDA, &gptq_gemm_rdna3_wmma);

  rocm_ops.def(
      "moe_gptq_gemm_rdna3(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor b_qzeros, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_gptq_gemm_rdna3", torch::kCUDA, &moe_gptq_gemm_rdna3);
#endif

  // W4A16 fused MoE GEMM for gfx906 (Vega 20, no MFMA). Works on any ROCm
  // target; selected at runtime on gfx906.
  // act_limit/act_alpha describe the gated activation for the fused path 6
  // (act_limit <= 0 = no clamp); they default to "not a fused call" together
  // with fused2=False, so every existing caller is byte-identical.
  rocm_ops.def(
      "moe_gptq_gemm_gfx906(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor b_qzeros, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk, int zero_offset, float act_limit = -1.0, "
      "float act_alpha = 1.0, bool fused2 = False) -> ()");
  rocm_ops.impl("moe_gptq_gemm_gfx906", torch::kCUDA,
                &moe_gptq_gemm_gfx906);

  // Test-only: read-and-reset the M=1 gemm dispatch-path marker (see
  // csrc/rocm/moe_q_gemm_gfx906.cu). Lets tests assert which tile ran despite
  // the kernels' atomic (non-bit-reproducible) accumulation. Zero-arg op —
  // device dispatch has nothing to key on, so it is registered via
  // CompositeExplicitAutograd below (the codebase pattern for zero-tensor
  // ops); the impl is a device-independent atomic exchange that returns 0
  // when no M=1 gemm ran in this process.
  rocm_ops.def("take_moe_m1_dispatch_path() -> int");

  // M=1 W16A16 dense GEMV for gfx906 (Phase 3 P3-2b). Works on any ROCm
  // target; selected at runtime on gfx906.
  rocm_ops.def(
      "dense_gemv_gfx906(Tensor weight, Tensor x, int kchunk) -> Tensor");
  rocm_ops.impl("dense_gemv_gfx906", torch::kCUDA, &dense_gemv_gfx906);

  // M<=4 W16A16 dense GEMM (GEMV-family) for gfx906 spec decode (L1').
  rocm_ops.def(
      "dense_gemv_m4_gfx906(Tensor weight, Tensor x, int kchunk) -> Tensor");
  rocm_ops.impl("dense_gemv_m4_gfx906", torch::kCUDA, &dense_gemv_m4_gfx906);

  // M<=4 W16A16 dense GEMM with FP32 output for gfx906 (unembedding_fp32).
  rocm_ops.def(
      "dense_gemv_f32_m_gfx906(Tensor weight, Tensor x, int rpt) -> Tensor");
  rocm_ops.impl("dense_gemv_f32_m_gfx906", torch::kCUDA,
                &dense_gemv_f32_m_gfx906);

  // M=1 W8A16 int8-weight dense GEMV for gfx906 (NH-2'). weight [N, K]
  // pre-shifted signed int8, scale [N] fp16 per-channel, x [K] fp16.
  rocm_ops.def(
      "dense_gemv_i8_gfx906(Tensor weight, Tensor scale, Tensor x, int kchunk) -> Tensor");
  rocm_ops.impl("dense_gemv_i8_gfx906", torch::kCUDA, &dense_gemv_i8_gfx906);

  // M<=4 W8A16 int8-weight dense GEMM (GEMV-family) for gfx906 spec decode
  // (NH-2'). x is [M, K], 1 <= M <= 4.
  rocm_ops.def(
      "dense_gemv_i8_m4_gfx906(Tensor weight, Tensor scale, Tensor x, int kchunk) -> Tensor");
  rocm_ops.impl("dense_gemv_i8_m4_gfx906", torch::kCUDA, &dense_gemv_i8_m4_gfx906);

  // W4A8 dense GEMV/GEMM for gfx906 (group size 128, Exllama-shuffled int4
  // weights, dynamically quantised int8 activations, v_dot4_i32_i8).
  rocm_ops.def(
      "w4a8_dense_gfx906(Tensor x, Tensor wq, Tensor ws, Tensor? wz, int gs, int ksplit) -> Tensor");
  rocm_ops.impl("w4a8_dense_gfx906", torch::kCUDA, &w4a8_dense_gfx906);

  rocm_ops.def(
      "w4a8_single_gemm_gfx906(Tensor weight_tile, Tensor weight_scale, Tensor x) -> Tensor");
  rocm_ops.impl("w4a8_single_gemm_gfx906", torch::kCUDA,
                &w4a8_single_gemm_gfx906);

  rocm_ops.def(
      "moe_gptq_gemm_w4a8_gfx906(Tensor a, Tensor! c, Tensor b_q_weight, Tensor b_scales, Tensor b_qzeros, Tensor topk_weights, Tensor sorted_token_ids, Tensor expert_ids, Tensor num_tokens_post_padded, int top_k, int block_size_m, bool mul_topk_weight, int output_topk, int zero_offset) -> ()");
  rocm_ops.impl("moe_gptq_gemm_w4a8_gfx906", torch::kCUDA,
                &moe_gptq_gemm_w4a8_gfx906);

  rocm_ops.def(
      "mla_sparse_paged_prefill_gfx906(Tensor q, Tensor kv_c_cache, Tensor logical_indices, Tensor block_table, Tensor token_to_req) -> Tensor");
  rocm_ops.impl("mla_sparse_paged_prefill_gfx906", torch::kCUDA,
                &mla_sparse_paged_prefill_gfx906);

  rocm_ops.def(
      "mla_sparse_paged_prefill_lse_gfx906(Tensor q, Tensor kv_c_cache, Tensor logical_indices, Tensor block_table, Tensor token_to_req) -> (Tensor, Tensor)");
  rocm_ops.impl("mla_sparse_paged_prefill_lse_gfx906", torch::kCUDA,
                &mla_sparse_paged_prefill_lse_gfx906);

  rocm_ops.def(
      "mla_sparse_paged_decode_gfx906(Tensor q, Tensor kv_c_cache, Tensor topk_indices, Tensor block_table, float scale) -> (Tensor, Tensor)");
  rocm_ops.impl("mla_sparse_paged_decode_gfx906", torch::kCUDA,
                &mla_sparse_paged_decode_gfx906);

  rocm_ops.def(
      "fp8_paged_mqa_logits_gfx906(Tensor q, Tensor kv_cache, Tensor weights, Tensor context_lens, Tensor block_tables, Tensor! out, bool preshuffle) -> ()");
  rocm_ops.impl("fp8_paged_mqa_logits_gfx906", torch::kCUDA,
                &fp8_paged_mqa_logits_gfx906);

  rocm_ops.def(
      "mhc_post_gfx906(Tensor x, Tensor residual, Tensor post_layer_mix, Tensor comb_res_mix) -> Tensor");
  rocm_ops.impl("mhc_post_gfx906", torch::kCUDA, &mhc_post_gfx906);

  rocm_ops.def(
      "mhc_pre_gfx906(Tensor residual, Tensor fn, Tensor hc_scale, Tensor hc_base, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult_value, int sinkhorn_repeat, Tensor? norm_weight, float norm_eps) -> (Tensor, Tensor, Tensor)");
  rocm_ops.impl("mhc_pre_gfx906", torch::kCUDA, &mhc_pre_gfx906);

  rocm_ops.def(
      "mhc_fused_post_pre_gfx906(Tensor x, Tensor residual, Tensor post_layer_mix, Tensor comb_res_mix, Tensor fn, Tensor hc_scale, Tensor hc_base, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult_value, int sinkhorn_repeat, Tensor? norm_weight, float norm_eps) -> (Tensor, Tensor, Tensor, Tensor)");
  rocm_ops.impl("mhc_fused_post_pre_gfx906", torch::kCUDA,
                &mhc_fused_post_pre_gfx906);

  rocm_ops.def(
      "kda_fg_b_proj_gfx906(Tensor f_a, Tensor w_f, Tensor g_a, Tensor w_g) -> (Tensor, Tensor)");
  rocm_ops.impl("kda_fg_b_proj_gfx906", torch::kCUDA, &kda_fg_b_proj_gfx906);

  rocm_ops.def(
      "rms_norm_gated_gfx906(Tensor x, Tensor g, Tensor? weight, float eps, bool is_sigmoid) -> Tensor");
  rocm_ops.impl("rms_norm_gated_gfx906", torch::kCUDA,
                &rms_norm_gated_gfx906);

  // M=1 fused moe_align + count_and_sort for gfx906 (C1 stage 1;
  // E=256, topk=8, block_size=1). One 128-thread CTA replaces the
  // two-kernel generic chain for the decode shape.
  rocm_ops.def(
      "moe_align_block_size_m1_gfx906(Tensor topk_ids, int num_experts, "
      "int block_size, Tensor! sorted_token_ids, Tensor! expert_ids, "
      "Tensor! num_tokens_post_pad) -> ()");
  rocm_ops.impl("moe_align_block_size_m1_gfx906", torch::kCUDA,
                &moe_align_block_size_m1_gfx906);

  rocm_ops.def(
      "fp16_gemm_skinny_gfx906(Tensor x, Tensor w, Tensor? out=None) -> Tensor");
  rocm_ops.impl("fp16_gemm_skinny_gfx906", torch::kCUDA,
                &fp16_gemm_skinny_gfx906);

  rocm_ops.def(
      "fp8_paged_mqa_logits_gfx906_v2(Tensor q, Tensor kv_cache, Tensor weights, Tensor context_lens, Tensor block_tables, Tensor! out, bool preshuffle) -> ()");
  rocm_ops.impl("fp8_paged_mqa_logits_gfx906_v2", torch::kCUDA,
                &fp8_paged_mqa_logits_gfx906_v2);

  rocm_ops.def(
      "top_k_per_row_2048_gfx906(Tensor logits, Tensor row_starts, Tensor row_ends, Tensor! indices, int num_rows, int stride0, int stride1, int topk) -> ()");
  rocm_ops.impl("top_k_per_row_2048_gfx906", torch::kCUDA,
                &top_k_per_row_2048_gfx906);

  rocm_ops.def(
      "mla_sparse_paged_decode_gfx906_v2(Tensor q, Tensor kv_c_cache, Tensor topk_indices, Tensor block_table, float scale) -> (Tensor, Tensor)");
  rocm_ops.impl("mla_sparse_paged_decode_gfx906_v2", torch::kCUDA,
                &mla_sparse_paged_decode_gfx906_v2);

  rocm_ops.def(
      "pack_router_weight_gfx906(Tensor w_gate, int CE=64) -> Tensor");
  rocm_ops.impl("pack_router_weight_gfx906", torch::kCUDA,
                &pack_router_weight_gfx906);

  rocm_ops.def(
      "router_gemm_topk_gfx906(Tensor x, Tensor w_gate, Tensor e_bias, int topk, float routed_scaling_factor, bool renormalize, Tensor? logits_out=None, int num_experts=-1) -> (Tensor, Tensor)");
  rocm_ops.impl("router_gemm_topk_gfx906", torch::kCUDA,
                &router_gemm_topk_gfx906);

  rocm_ops.def(
      "moe_gemm1_m9_gfx906(Tensor x, Tensor w1, Tensor w1_s, Tensor w1_zp, Tensor topk_ids, Tensor? out=None) -> Tensor");
  rocm_ops.impl("moe_gemm1_m9_gfx906", torch::kCUDA,
                &moe_gemm1_m9_gfx906);

  rocm_ops.def(
      "moe_fused2_m9_res_gfx906(Tensor a, Tensor w2, Tensor w2_s, Tensor w2_zp, Tensor topk_w, Tensor topk_ids, float act_limit=-1.0, float act_alpha=1.0, Tensor? residual=None, Tensor? out=None) -> Tensor");
  rocm_ops.impl("moe_fused2_m9_res_gfx906", torch::kCUDA,
                &moe_fused2_m9_res_gfx906);

  rocm_ops.def(
      "mxfp4_moe_decode_gfx906(Tensor x, Tensor w1, Tensor w1_s, Tensor w2, Tensor w2_s, Tensor topk_ids, Tensor topk_weights, float clamp_scale=16.0) -> Tensor");
  rocm_ops.impl("mxfp4_moe_decode_gfx906", torch::kCUDA,
                &mxfp4_moe_decode_gfx906);

  rocm_ops.def(
      "mxfp4_moe_prefill_w4a8_gfx906(Tensor x, Tensor w1, Tensor w1_s, Tensor w2, Tensor w2_s, Tensor topk_weights, Tensor sorted_token_ids, Tensor expert_ids, Tensor num_tokens_post_padded, int top_k, int block_size_m, float clamp_scale=16.0) -> Tensor");
  rocm_ops.impl("mxfp4_moe_prefill_w4a8_gfx906", torch::kCUDA,
                &mxfp4_moe_prefill_w4a8_gfx906);

  rocm_ops.def(
      "sparse_mqa_fp8_decode_gfx906(Tensor q, Tensor kv, Tensor indices, float sm_scale, Tensor? topk_length=None, Tensor? out=None) -> (Tensor, Tensor, Tensor)");
  rocm_ops.impl("sparse_mqa_fp8_decode_gfx906", torch::kCUDA,
                &sparse_mqa_fp8_decode_gfx906);

  rocm_ops.def(
      "sparse_mqa_fp16_decode_gfx906(Tensor q, Tensor kv, Tensor indices, float sm_scale, Tensor? topk_length=None, Tensor? out=None) -> (Tensor, Tensor, Tensor)");
  rocm_ops.impl("sparse_mqa_fp16_decode_gfx906", torch::kCUDA,
                &sparse_mqa_fp16_decode_gfx906);

  // Custom attention op
  // Compute the attention between an input query and the cached
  // keys/values using PagedAttention.
  rocm_ops.def(
      "paged_attention(Tensor! out, Tensor exp_sums,"
      "                Tensor max_logits, Tensor tmp_out,"
      "                Tensor query, Tensor key_cache,"
      "                Tensor value_cache, int num_kv_heads,"
      "                float scale, Tensor block_tables,"
      "                Tensor seq_lens,"
      "                Tensor? query_start_loc,"
      "                int block_size,"
      "                int max_seq_len,"
      "                Tensor? alibi_slopes,"
      "                str kv_cache_dtype,"
      "                Tensor k_scale, Tensor v_scale,"
      "                Tensor? fp8_out_scale,"
      "                str mfma_type) -> ()");
  rocm_ops.impl("paged_attention", torch::kCUDA, &paged_attention);
}

// take_moe_m1_dispatch_path takes no tensors, so device dispatch has nothing
// to key on; a CompositeExplicitAutograd impl makes it callable from Python
// (same pattern as _C_cuda_utils' zero-tensor ops in
// csrc/libtorch_stable/torch_bindings.cpp). The non-stable API registers the
// raw function pointer directly (no TORCH_BOX, which is stable-ABI only).
TORCH_LIBRARY_IMPL(TORCH_EXTENSION_NAME, CompositeExplicitAutograd, rocm_ops_impl) {
  rocm_ops_impl.impl("take_moe_m1_dispatch_path", take_moe_m1_dispatch_path);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
