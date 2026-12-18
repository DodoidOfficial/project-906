"""Offline gate for VLLM_GFX906_PP_PACK_MHC single-buffer PP boundary packing."""

import sys
from types import SimpleNamespace

import torch

from vllm.models.glm5next.common.model import Glm5NextModel
from vllm.sequence import IntermediateTensors

device = "cuda:0"
torch.manual_seed(0)
failures = 0


def make_stub_model(hidden_size=4096, hc_mult=4):
    stub = SimpleNamespace(
        config=SimpleNamespace(hidden_size=hidden_size, hc_mult=hc_mult, mhc=True),
        _pp_pack_mhc=True,
        _pp_pack_dtype=None,
    )
    stub._pp_mhc_layout = Glm5NextModel._pp_mhc_layout.__get__(stub, SimpleNamespace)
    stub.make_empty_intermediate_tensors = (
        Glm5NextModel.make_empty_intermediate_tensors.__get__(stub, SimpleNamespace)
    )
    return stub


def pack_mhc(hs, res, post, comb):
    B = hs.shape[0]
    packed = torch.cat(
        [
            hs.contiguous().view(torch.uint8).view(B, -1),
            res.contiguous().view(torch.uint8).view(B, -1),
            post.contiguous().view(torch.uint8).view(B, -1),
            comb.contiguous().view(torch.uint8).view(B, -1),
        ],
        dim=1,
    )
    return IntermediateTensors({"mhc_packed": packed})


def unpack_mhc(stub, inter, act_dtype):
    packed = inter["mhc_packed"]
    B = packed.shape[0]
    b_hs, b_res, b_post, _, _ = stub._pp_mhc_layout(act_dtype)
    o1 = b_hs
    o2 = o1 + b_res
    o3 = o2 + b_post
    n = stub.config.hc_mult
    h = stub.config.hidden_size
    hs = packed[:, :o1].contiguous().view(act_dtype).view(B, h)
    res = packed[:, o1:o2].contiguous().view(act_dtype).view(B, n, h)
    post = packed[:, o2:o3].contiguous().view(torch.float32).view(B, n, 1)
    comb = packed[:, o3:].contiguous().view(torch.float32).view(B, n, n)
    return hs, res, post, comb


stub = make_stub_model()
for B in (1, 3, 2048):
    hs = torch.randn((B, 4096), dtype=torch.float16, device=device)
    res = torch.randn((B, 4, 4096), dtype=torch.float16, device=device)
    post = torch.randn((B, 4, 1), dtype=torch.float32, device=device)
    comb = torch.randn((B, 4, 4), dtype=torch.float32, device=device)
    inter = pack_mhc(hs, res, post, comb)
    empty = stub.make_empty_intermediate_tensors(B, torch.float16, device)
    ok_shape = inter["mhc_packed"].shape == empty["mhc_packed"].shape
    hs2, res2, post2, comb2 = unpack_mhc(stub, inter, torch.float16)
    ok_eq = (
        torch.equal(hs, hs2)
        and torch.equal(res, res2)
        and torch.equal(post, post2)
        and torch.equal(comb, comb2)
    )
    ok = ok_shape and ok_eq
    print(f"  [{'PASS' if ok else 'FAIL'}] roundtrip B={B}: shape={ok_shape} equal={ok_eq}")
    if not ok:
        failures += 1

# Slicing and empty_like
inter4 = stub.make_empty_intermediate_tensors(4, torch.float16, device)
empty4 = IntermediateTensors.empty_like(inter4)
ok_like = empty4["mhc_packed"].shape == inter4["mhc_packed"].shape
for k in (1, 3):
    hs = torch.randn((4, 4096), dtype=torch.float16, device=device)
    res = torch.randn((4, 4, 4096), dtype=torch.float16, device=device)
    post = torch.randn((4, 4, 1), dtype=torch.float32, device=device)
    comb = torch.randn((4, 4, 4), dtype=torch.float32, device=device)
    sliced = pack_mhc(hs, res, post, comb)[:k]
    hs_k, res_k, post_k, comb_k = unpack_mhc(stub, sliced, torch.float16)
    ok_s = (
        torch.equal(hs[:k], hs_k)
        and torch.equal(res[:k], res_k)
        and torch.equal(post[:k], post_k)
        and torch.equal(comb[:k], comb_k)
    )
    ok = ok_like and ok_s
    print(f"  [{'PASS' if ok else 'FAIL'}] slice[:{k}] + empty_like: {ok}")
    if not ok:
        failures += 1

# HIP-graph capture + replay
B = 3
s_hs = torch.randn((B, 4096), dtype=torch.float16, device=device)
s_res = torch.randn((B, 4, 4096), dtype=torch.float16, device=device)
s_post = torch.randn((B, 4, 1), dtype=torch.float32, device=device)
s_comb = torch.randn((B, 4, 4), dtype=torch.float32, device=device)
static_inter = stub.make_empty_intermediate_tensors(B, torch.float16, device)

# Warmup
_ = pack_mhc(s_hs, s_res, s_post, s_comb)
_ = unpack_mhc(stub, static_inter, torch.float16)
torch.cuda.synchronize()

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    g_inter = pack_mhc(s_hs, s_res, s_post, s_comb)
    static_inter["mhc_packed"].copy_(g_inter["mhc_packed"])
    g_hs, g_res, g_post, g_comb = unpack_mhc(stub, static_inter, torch.float16)

# Mutate inputs after capture and replay
s_hs.fill_(1.25)
s_res.fill_(-0.5)
s_post.fill_(0.75)
s_comb.fill_(0.125)
g.replay()
torch.cuda.synchronize()
ok_graph = (
    torch.equal(g_hs, s_hs)
    and torch.equal(g_res, s_res)
    and torch.equal(g_post, s_post)
    and torch.equal(g_comb, s_comb)
)
print(f"  [{'PASS' if ok_graph else 'FAIL'}] hip_graph_capture_replay B={B}: {ok_graph}")
if not ok_graph:
    failures += 1

if failures == 0:
    print("GATE: PASS")
    sys.exit(0)
else:
    print(f"GATE: FAIL ({failures})")
    sys.exit(1)
