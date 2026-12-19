"""CPU-only Stage-1 verification for NemoChonk / MistralLarge5 on gfx906."""

import json
import urllib.request
import pytest
import torch
import torch.nn.functional as F

from vllm.transformers_utils.configs.mistral import adapt_config_dict
from vllm.models.mistral.common.layer_pattern import parse_hybrid_layer_pattern
from vllm.models.mistral.mistral_large5.nvidia.gfx906_mxfp4 import (
    Gfx906Mxfp4Config,
    Gfx906Mxfp4MoEMethod,
    clamped_relu2,
    decode_e8m0,
    dequantize_mxfp4_block32,
)

# Exact NemoChonk-Nano-95B-A7B-Preview layer pattern and key dimensions
NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"

NANO_PARAMS = {
    "dim": 3072,
    "n_layers": 72,
    "head_dim": 256,
    "hidden_dim": 12288,
    "n_heads": 16,
    "n_kv_heads": 1,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "vocab_size": 262144,
    "tied_embeddings": False,
    "max_position_embeddings": 1048576,
    "nope": "nope",
    "dsa": {
        "topk": 2048,
        "n_heads": 4,
        "head_dim": 128,
        "rope_head_dim": 0,
        "match_nope": True,
        "ssmax_scaling": False,
        "norm_eps": 1e-6,
        "sharing": ",".join(
            ["full" if i in (5, 12, 21, 30, 39, 48, 57, 64) else "off" for i in range(72)]
        ),
        "fp8_indexer": True,
        "fp8_kv_cache": True,
    },
    "moe": {
        "expert_parallel": 1,
        "expert_model_parallel": 1,
        "route_every_n": 1,
        "first_k_dense_replace": 0,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "num_expert_groups": 1,
        "num_expert_groups_per_tok": 1,
        "routed_scale": 3.16,
        "expert_hidden_dim": 4096,
        "num_shared_experts": 1,
        "expert_latent_dim": 768,
        "expert_latent_rms_norm": True,
        "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4",
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": True,
        "router_bias_space": "score",
    },
    "mtp": {
        "n_layers": 1,
        "depth": 3,
        "target_activation_layers": "-1",
        "norm_strategy": "megatron",
        "is_moe": True,
        "nope": "nope",
        "shortcut_moe": True,
    },
    "hybrid_layer_pattern": NANO_PATTERN,
    "layer_naming_convention": "megatron",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "gdp": {
        "n_qk_heads": 24,
        "n_v_heads": 24,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "decay": {"activation": "softplus", "lower_bound": None},
        "num_householder": 3,
    },
    "residual": {
        "wide_residual": {
            "num_residuals": 3,
            "wide_embedding": False,
            "write_init_scale": 0.01,
            "retention": {"init": 0.999, "max_forget": 0.1},
        }
    },
    "quantization": {
        "qscheme_act": "BLOCK",
        "qformat_weight": "fp8_e4m3",
        "qdynamic_act": True,
        "qscheme_weight": "BLOCK",
        "use_ue8m0_for_qscales": True,
        "block_size_out": 1,
        "block_size_in": 32,
        "quantize_kv_a": False,
        "qformat_act": "fp8_e4m3",
        "quantize_attn_projections": True,
        "quantize_indexer_q_projection": True,
    },
    "converted": {"PackMxfp4RoutedExperts": True},
}


def test_layer_pattern_counts():
    mixers, ffns = parse_hybrid_layer_pattern(NANO_PATTERN)
    assert mixers.count("linear_attention") == 32
    assert mixers.count("full_attention") == 8
    assert ffns.count("moe") == 28
    assert ffns.count("dense") == 4
    assert len(mixers) == 40
    assert len(NANO_PATTERN) == 72


def test_adapt_config_dict_nemochonk():
    import copy
    cfg = adapt_config_dict(copy.deepcopy(NANO_PARAMS), {})
    assert cfg.model_type == "mistral_large5"
    assert cfg.architectures == ["MistralLarge5ForCausalLM"]
    assert cfg.n_routed_experts == 512
    assert cfg.num_experts_per_tok == 10
    assert cfg.moe_intermediate_size == 4096
    assert cfg.max_position_embeddings == 1048576
    assert cfg.index_topk == 2048
    assert cfg.index_n_heads == 4


def test_e2m1_lut_and_e8m0_exact():
    # Test all 16 E2M1 codes packed in pairs with scale=1.0 (e8m0=127)
    packed = torch.tensor([[i | ((15 - i) << 4) for i in range(16)]], dtype=torch.uint8)
    scale = torch.tensor([[127]], dtype=torch.uint8)
    got = dequantize_mxfp4_block32(packed, scale, out_dtype=torch.float32)
    lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
           -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    expected = torch.tensor([[lut[i] for i in range(16) for i in (i,)]], dtype=torch.float32)
    # Interleaved check
    exp_full = torch.tensor(
        [[val for i in range(16) for val in (lut[i], lut[15 - i])]],
        dtype=torch.float32,
    )
    assert torch.equal(got, exp_full)
    assert decode_e8m0(torch.tensor([0, 126, 127, 128], dtype=torch.uint8)).tolist() == [
        2.0**-127, 0.5, 1.0, 2.0
    ]


def test_gfx906_mxfp4_moe_tp_parity():
    torch.manual_seed(0)
    E, K, N, TOPK, M = 8, 64, 128, 3, 4
    w1_p = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8)
    w1_s = torch.randint(124, 130, (E, N, K // 32), dtype=torch.uint8)
    w2_p = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8)
    w2_s = torch.randint(124, 130, (E, K, N // 32), dtype=torch.uint8)
    x = torch.randn(M, K, dtype=torch.float16) * 0.25
    topk_ids = torch.randint(0, E, (M, TOPK), dtype=torch.int32)
    topk_w = torch.softmax(torch.randn(M, TOPK), dim=-1) * 3.16

    # Full reference (TP=1)
    ref_layer = torch.nn.Module()
    method_full = Gfx906Mxfp4MoEMethod(clamp_scale=16.0)
    method_full.create_weights(ref_layer, E, K, N, torch.float16)
    method_full.load_packed_mxfp4_weights(ref_layer, w1_p, w1_s, w2_p, w2_s, tp_rank=0, tp_size=1)
    out_ref = method_full.apply(ref_layer, x, topk_w, topk_ids)

    # Sharded TP=2 and TP=4 must sum to exact TP=1 output
    for tp_size in (2, 4):
        acc = torch.zeros_like(out_ref, dtype=torch.float32)
        for r in range(tp_size):
            layer_r = torch.nn.Module()
            m_r = Gfx906Mxfp4MoEMethod(clamp_scale=16.0)
            m_r.create_weights(layer_r, E, K, N // tp_size, torch.float16)
            m_r.load_packed_mxfp4_weights(layer_r, w1_p, w1_s, w2_p, w2_s, tp_rank=r, tp_size=tp_size)
            acc += m_r.apply(layer_r, x, topk_w, topk_ids).float()
        max_err = (acc - out_ref.float()).abs().max().item()
        rel_err = max_err / max(out_ref.float().abs().max().item(), 1e-6)
        assert rel_err < 5e-3, f"TP={tp_size} mismatch: rel_err={rel_err}"

    # Verify config routing
    cfg = Gfx906Mxfp4Config()
    assert cfg.get_name() == "gfx906_mxfp4"
    assert torch.float16 in cfg.get_supported_act_dtypes()


if __name__ == "__main__":
    test_layer_pattern_counts()
    test_adapt_config_dict_nemochonk()
    test_e2m1_lut_and_e8m0_exact()
    test_gfx906_mxfp4_moe_tp_parity()
    print("STAGE1_CPU_TESTS_OK")
