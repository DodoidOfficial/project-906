#pragma once

#include <torch/all.h>

torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                    const int64_t rows_per_block);

torch::Tensor wvSplitK(const at::Tensor& in_a, const at::Tensor& in_b,
                       const std::optional<at::Tensor>& in_bias,
                       const int64_t CuCount);

torch::Tensor wvSplitK_int4_g(const at::Tensor& in_a, const at::Tensor& in_b,
                              const at::Tensor& in_scale,
                              const std::optional<at::Tensor>& in_zero_points,
                              const std::optional<at::Tensor>& in_bias,
                              const int64_t CuCount, const int64_t group_size);

torch::Tensor wvSplitKrc(const at::Tensor& in_a, const at::Tensor& in_b,
                         const std::optional<at::Tensor>& in_bias,
                         const int64_t CuCount);

void wvSplitKQ(const at::Tensor& in_a, const at::Tensor& in_b,
               const std::optional<at::Tensor>& in_bias, at::Tensor& out_c,
               const at::Tensor& scale_a, const at::Tensor& scale_b,
               const int64_t CuCount);

torch::Tensor gptq_gemm_rdna3(torch::Tensor a, torch::Tensor b_q_weight,
                              torch::Tensor b_qzeros, torch::Tensor b_scales,
                              bool use_v2_format);

torch::Tensor gptq_gemm_rdna3_wmma(torch::Tensor a, torch::Tensor b_q_weight,
                                   torch::Tensor b_qzeros,
                                   torch::Tensor b_scales, bool use_v2_format);

void moe_gptq_gemm_rdna3(torch::Tensor a, torch::Tensor c,
                         torch::Tensor b_q_weight, torch::Tensor b_scales,
                         torch::Tensor b_qzeros, torch::Tensor topk_weights,
                         torch::Tensor sorted_token_ids,
                         torch::Tensor expert_ids,
                         torch::Tensor num_tokens_post_padded, int64_t top_k,
                         int64_t block_size_m, bool mul_topk_weight,
                         int64_t output_topk);

// `fused2` selects path 6: the kernel does the gated activation, the W4 gemm2
// and the router-weighted top-k reduce in one launch, so `a` is the GEMM1
// output [em, 2*size_k] ([gate | up]) rather than an activated [em, size_k],
// `c` is NOT pre-zeroed, and `act_limit`/`act_alpha` carry the activation
// config (act_limit <= 0 = no clamp; beta is unsupported and gated out in
// Python). See csrc/rocm/moe_q_gemm_gfx906.cu and
// docs/gfx906/glm53-flash.md.
void moe_gptq_gemm_gfx906(torch::Tensor a, torch::Tensor c,
                          torch::Tensor b_q_weight, torch::Tensor b_scales,
                          torch::Tensor b_qzeros, torch::Tensor topk_weights,
                          torch::Tensor sorted_token_ids,
                          torch::Tensor expert_ids,
                          torch::Tensor num_tokens_post_padded,
                          int64_t top_k, int64_t block_size_m,
                          bool mul_topk_weight, int64_t output_topk,
                          int64_t zero_offset, double act_limit,
                          double act_alpha, bool fused2);

// Test-only: returns the M=1 gemm dispatch-path marker set by the most recent
// moe_gptq_gemm_gfx906 call (0 = legacy <1,4> gemm1 opt-out, 1 = v2 512-thread
// gemm2, 2 = legacy <1,4> gemm2 fallback, 3 = default <1,2> gemm1, 4 = v2
// gemm1 direct-store, 5 = v3 single-CTA gemm2, 6 = fused act+gemm2+reduce)
// and resets it to 0. Needed because the M=1 kernels are atomic-accumulated and therefore
// not bit-reproducible run-to-run — output comparison cannot prove which tile
// ran (see csrc/rocm/moe_q_gemm_gfx906.cu). Returns int64_t (schema "int").
int64_t take_moe_m1_dispatch_path();

// M<=4 W16A16 dense GEMM (GEMV-family) for gfx906 spec decode (L1').
torch::Tensor dense_gemv_m4_gfx906(torch::Tensor weight, torch::Tensor x,
                                   int64_t kchunk);

// M<=4 W16A16 dense GEMM with FP32 output for gfx906 (unembedding_fp32
// lm_head): weight [N, K] fp16, x [M, K] fp16, returns [M, N] float32.
torch::Tensor dense_gemv_f32_m_gfx906(torch::Tensor weight, torch::Tensor x,
                                       int64_t rpt);

// M=1 W8A16 int8-weight dense GEMV for gfx906 (NH-2'; see
// dense_gemv_gfx906.cu). weight [N, K] row-major pre-shifted signed int8
// (CompressedTensorsW8A16ChannelDequant convention: w = weight * scale),
// scale [N] fp16 per-channel, x [K] fp16. kchunk 512|1024|2048|4096 BYTES
// of weight per thread-slice (must divide K when split; >= K means a
// single pass). K % 16 == 0 required. Returns out [1, N] fp16.
torch::Tensor dense_gemv_i8_gfx906(torch::Tensor weight, torch::Tensor scale,
                                   torch::Tensor x, int64_t kchunk);

// M<=4 W8A16 int8-weight dense GEMM (GEMV-family) for gfx906 spec decode
// (NH-2'). Same conventions as dense_gemv_i8_gfx906; x is [M, K] with
// 1 <= M <= 4. Returns out [M, N] fp16.
torch::Tensor dense_gemv_i8_m4_gfx906(torch::Tensor weight, torch::Tensor scale,
                                      torch::Tensor x, int64_t kchunk);

// W4A8 dense GEMV/GEMM for gfx906 (GPTQ/Exllama-shuffled int4 weights, group
// size 128, dynamically quantised int8 activations + v_dot4_i32_i8). x [M,K]
// fp16, wq [K/8,N] int32, ws [K/128,N] fp16, wz optional [K/128,N/8] int32.
// Returns out [M,N] fp16. See csrc/rocm/w4a8_gemm_gfx906.cuh.
torch::Tensor w4a8_dense_gfx906(torch::Tensor x, torch::Tensor wq,
                                torch::Tensor ws,
                                std::optional<torch::Tensor> wz, int64_t gs,
                                int64_t ksplit);

// Single-layout W4A8 dense GEMV/GEMM for gfx906. weight_tile is uint8
// [K/32, N, 16] (pre-baked nibble tile), weight_scale is fp16 [K/128, N]
// (per-128-group scales), x is fp16 [M, K]. Returns fp16 [M, N]. Handles all
// M >= 1 (fused M=1, lane-col M=2..8, rows8 M=9..64, pg44 M>64).
torch::Tensor w4a8_single_gemm_gfx906(torch::Tensor weight_tile,
                                      torch::Tensor weight_scale,
                                      torch::Tensor x);

// W4A8 MoE prefill GEMM (block_size_m=8) for gfx906. Same argument convention
// as moe_gptq_gemm_gfx906 for the prefill path.
void moe_gptq_gemm_w4a8_gfx906(torch::Tensor a, torch::Tensor c,
                               torch::Tensor b_q_weight,
                               torch::Tensor b_scales, torch::Tensor b_qzeros,
                               torch::Tensor topk_weights,
                               torch::Tensor sorted_token_ids,
                               torch::Tensor expert_ids,
                               torch::Tensor num_tokens_post_padded,
                               int64_t top_k, int64_t block_size_m,
                               bool mul_topk_weight, int64_t output_topk,
                               int64_t zero_offset);

// M=1 W16A16 dense GEMV for gfx906 (P3-2b; see dense_gemv_gfx906.cu).
// weight [N, K] row-major fp16, x [1, K] fp16, kchunk 512|1024|2048|4096 (divides K).
// Returns out [1, N] fp16.
torch::Tensor dense_gemv_gfx906(torch::Tensor weight, torch::Tensor x,
                                int64_t kchunk);

// M=1 fused moe_align_block_size + count_and_sort for gfx906, E=256,
// topk=8, block_size=1 (C1 stage 1; see moe_align_m1_gfx906.cu).
// Buffers are the wrapper-convention sizes for this shape (8 / 8 / 1).
void moe_align_block_size_m1_gfx906(torch::Tensor topk_ids,          // [1, 8] i32
                                    int64_t num_experts,             // 256
                                    int64_t block_size,              // 1
                                    torch::Tensor sorted_token_ids,  // [8] i32
                                    torch::Tensor expert_ids,        // [8] i32
                                    torch::Tensor num_tokens_post_pad);  // [1] i32

void paged_attention(
    torch::Tensor& out, torch::Tensor& exp_sums, torch::Tensor& max_logits,
    torch::Tensor& tmp_out, torch::Tensor& query, torch::Tensor& key_cache,
    torch::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::Tensor& block_tables, torch::Tensor& seq_lens,
    const std::optional<torch::Tensor>& query_start_loc, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const std::optional<torch::Tensor>& fp8_out_scale,
    const std::string& mfma_type);

torch::Tensor mla_sparse_paged_prefill_gfx906(
    torch::Tensor q, torch::Tensor kv_c_cache, torch::Tensor logical_indices,
    torch::Tensor block_table, torch::Tensor token_to_req);

std::tuple<torch::Tensor, torch::Tensor> mla_sparse_paged_prefill_lse_gfx906(
    torch::Tensor q, torch::Tensor kv_c_cache, torch::Tensor logical_indices,
    torch::Tensor block_table, torch::Tensor token_to_req);

std::tuple<torch::Tensor, torch::Tensor> mla_sparse_paged_decode_gfx906(
    torch::Tensor q, torch::Tensor kv_c_cache, torch::Tensor topk_indices,
    torch::Tensor block_table, double scale);

torch::Tensor mhc_post_gfx906(
    torch::Tensor x, torch::Tensor residual,
    torch::Tensor post_layer_mix, torch::Tensor comb_res_mix);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mhc_pre_gfx906(
    torch::Tensor residual, torch::Tensor fn,
    torch::Tensor hc_scale, torch::Tensor hc_base,
    double rms_eps, double hc_pre_eps, double hc_sinkhorn_eps,
    double hc_post_mult_value, int64_t sinkhorn_repeat,
    std::optional<torch::Tensor> norm_weight, double norm_eps);

std::tuple<torch::Tensor, torch::Tensor> kda_fg_b_proj_gfx906(
    torch::Tensor f_a, torch::Tensor w_f, torch::Tensor g_a, torch::Tensor w_g);

torch::Tensor rms_norm_gated_gfx906(
    torch::Tensor x, torch::Tensor g, std::optional<torch::Tensor> weight,
    double eps, bool is_sigmoid);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
mhc_fused_post_pre_gfx906(
    torch::Tensor x, torch::Tensor residual,
    torch::Tensor post_layer_mix, torch::Tensor comb_res_mix,
    torch::Tensor fn, torch::Tensor hc_scale, torch::Tensor hc_base,
    double rms_eps, double hc_pre_eps, double hc_sinkhorn_eps,
    double hc_post_mult_value, int64_t sinkhorn_repeat,
    std::optional<torch::Tensor> norm_weight, double norm_eps);

std::tuple<torch::Tensor, torch::Tensor> kda_fg_b_proj_gfx906(
    torch::Tensor f_a, torch::Tensor w_f, torch::Tensor g_a, torch::Tensor w_g);

torch::Tensor rms_norm_gated_gfx906(
    torch::Tensor x, torch::Tensor g, std::optional<torch::Tensor> weight,
    double eps, bool is_sigmoid);

void fp8_paged_mqa_logits_gfx906(
    torch::Tensor q, torch::Tensor kv_cache, torch::Tensor weights,
    torch::Tensor context_lens, torch::Tensor block_tables,
    torch::Tensor out, bool preshuffle);

torch::Tensor fp16_gemm_skinny_gfx906(
    torch::Tensor x, torch::Tensor w, std::optional<torch::Tensor> out_opt);

void fp8_paged_mqa_logits_gfx906_v2(
    torch::Tensor q, torch::Tensor kv_cache, torch::Tensor weights,
    torch::Tensor context_lens, torch::Tensor block_tables,
    torch::Tensor out, bool preshuffle);

void top_k_per_row_2048_gfx906(
    torch::Tensor logits, torch::Tensor row_starts, torch::Tensor row_ends,
    torch::Tensor indices, int64_t num_rows, int64_t stride0, int64_t stride1,
    int64_t topk);

std::tuple<torch::Tensor, torch::Tensor> mla_sparse_paged_decode_gfx906_v2(
    torch::Tensor q, torch::Tensor kv_c_cache, torch::Tensor topk_indices,
    torch::Tensor block_table, double scale);

at::Tensor pack_router_weight_gfx906(const at::Tensor& w_gate, int64_t CE);

std::tuple<at::Tensor, at::Tensor> router_gemm_topk_gfx906(
    const at::Tensor& x, const at::Tensor& w_gate, const at::Tensor& e_bias,
    int64_t topk, double routed_scaling_factor, bool renormalize,
    std::optional<at::Tensor> logits_opt, int64_t num_experts);

at::Tensor moe_gemm1_m9_gfx906(
    const at::Tensor& x, const at::Tensor& w1, const at::Tensor& w1_s,
    const at::Tensor& w1_zp, const at::Tensor& topk_ids,
    std::optional<at::Tensor> out_opt);

at::Tensor moe_fused2_m9_res_gfx906(
    const at::Tensor& a, const at::Tensor& w2, const at::Tensor& w2_s,
    const at::Tensor& w2_zp, const at::Tensor& topk_w,
    const at::Tensor& topk_ids, double act_limit, double act_alpha,
    std::optional<at::Tensor> residual_opt, std::optional<at::Tensor> out_opt);

torch::Tensor mxfp4_moe_decode_gfx906(
    torch::Tensor x, torch::Tensor w1, torch::Tensor w1_s,
    torch::Tensor w2, torch::Tensor w2_s, torch::Tensor topk_ids,
    torch::Tensor topk_weights, double clamp_scale);

torch::Tensor mxfp4_moe_prefill_w4a8_gfx906(
    torch::Tensor x, torch::Tensor w1, torch::Tensor w1_s,
    torch::Tensor w2, torch::Tensor w2_s, torch::Tensor topk_weights,
    torch::Tensor sorted_token_ids, torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_padded, int64_t top_k,
    int64_t block_size_m, double clamp_scale);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sparse_mqa_fp8_decode_gfx906(
    torch::Tensor q, torch::Tensor kv, torch::Tensor indices,
    double sm_scale, std::optional<torch::Tensor> topk_length_opt,
    std::optional<torch::Tensor> out_opt);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sparse_mqa_fp16_decode_gfx906(
    torch::Tensor q, torch::Tensor kv, torch::Tensor indices,
    double sm_scale, std::optional<torch::Tensor> topk_length_opt,
    std::optional<torch::Tensor> out_opt);
