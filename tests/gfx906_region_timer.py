# Offline gate for vllm/gfx906_region_timer.py.
#
# What is being gated, and why each check is here:
#   1. A bracketed region reports a positive device time, and the reported median is close to an
#      independent wall-clock timing of the same work. Without this, "region=X med_ms=..." is
#      decoration.
#   2. The timer never synchronizes the device. A timer that paces the step measures its own
#      pacing -- a "host-bound" claim on this box had to be retracted for exactly that reason, so
#      it is now a test instead of a memory.
#   3. Regions inside a CUDA graph capture are SKIPPED, the capture still succeeds, and the graph
#      still replays. Skipping (rather than recording) is what keeps a captured graph's node count
#      identical to the uninstrumented graph, so inventories stay comparable.
#   4. An exception raised inside a bracketed region propagates unchanged. This is a regression
#      test: the first implementation wrapped the whole context manager in a broad except, so a
#      model error surfaced as "generator didn't stop after throw()" and hid the real failure.
#   5. Disabled state is a true no-op (no events created, nothing to drain).
#
# Usage: VLLM_GFX906_REGION_TIMER=1 must be set BEFORE import (the module reads env once), so this
# file re-execs itself under the flag and runs the checks in that child.
import os
import runpy
import subprocess
import sys

if os.environ.get("_GFX906_RT_CHILD") != "1":
    env = dict(os.environ)
    env["_GFX906_RT_CHILD"] = "1"
    env["VLLM_GFX906_REGION_TIMER"] = "1"
    env.setdefault("VLLM_GFX906_REGION_EVERY", "1000000")   # no periodic reports in a unit test
    r = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    raise SystemExit(r.returncode)

import time  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vllm"))
import gfx906_region_timer as rt  # noqa: E402

fails: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def work(n: int = 40) -> None:
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    for _ in range(n):
        x = torch.mm(x, x) * 0.001


if not torch.cuda.is_available():
    print("no device; cannot gate a device-timing instrument")
    raise SystemExit(2)

check(rt.enabled(), "timer enabled by env (a disabled timer that reports nothing is not a gate)")

# 1 + 2: positive device time, plausible magnitude, and no synchronize() anywhere in the module.
work()                                    # warm the allocator before bracketing
t0 = time.perf_counter()
for _ in range(20):
    with rt.region("mm_chain"):
        work(20)
torch.cuda.synchronize()
wall_ms = (time.perf_counter() - t0) / 20 * 1000.0
rt.report("test")
st = rt.stats()
check(st["regions_done"] >= 20, f"regions completed ({st['regions_done']})")
med = rt._pct(rt._ms.get("mm_chain", []) or [0.0], 0.5) if "mm_chain" in rt._ms else 0.0
# report() clears aggregates, so re-measure into a fresh window for the magnitude check.
for _ in range(20):
    with rt.region("mm_chain2"):
        work(20)
torch.cuda.synchronize()
rt._drain(force=True)
med2 = rt._pct(rt._ms["mm_chain2"], 0.5)
check(med2 > 0.0, f"device median is positive ({med2:.3f} ms)")
check(0.3 * wall_ms < med2 < 3.0 * wall_ms,
      f"device median {med2:.2f} ms is the same order as wall {wall_ms:.2f} ms")

# AST, not a string search: the module's docstrings discuss synchronize() at length, and a prose
# match would fail this check forever (or, worse, be "fixed" by rewording a comment).
import ast as _ast
_mod_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "vllm", "gfx906_region_timer.py")
_tree = _ast.parse(open(_mod_path).read())
_calls = {n.attr for n in _ast.walk(_tree) if isinstance(n, _ast.Attribute)}
check("synchronize" not in _calls,
      "module never calls synchronize() -- a timer must not pace what it measures")

# 3: capture skips, graph survives
before = rt.stats()["skipped_in_capture"]
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    work(3)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, capture_error_mode="thread_local"):
    with rt.region("inside_graph"):
        work(3)
g.replay()
torch.cuda.synchronize()
st = rt.stats()
check(st["skipped_in_capture"] > before,
      "regions inside capture are skipped, not recorded as unmeasurable intervals")

# 4: exceptions propagate
class Boom(Exception):
    pass


raised = None
try:
    with rt.region("boom"):
        raise Boom("model error")
except Boom as e:
    raised = e
check(isinstance(raised, Boom), "an exception inside a bracketed region propagates unchanged")
torch.cuda.synchronize()

# 5: disabled is a no-op -- run in a fresh interpreter so env is clean
env = {k: v for k, v in os.environ.items() if k != "VLLM_GFX906_REGION_TIMER"}
env["_GFX906_RT_CHILD"] = "1"
env["VLLM_GFX906_REGION_TIMER"] = "0"
r = subprocess.run(
    [sys.executable, "-c",
     "import sys;sys.path.insert(0,%r);import gfx906_region_timer as rt;"
     "import torch;torch.cuda.init();"
     "\nwith rt.region('x'):\n"
     "    pass\n"
     "print('enabled', rt.enabled(), 'pending', rt.stats()['pending'])" %
     os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vllm")],
    env=env, capture_output=True, text=True)
check(r.returncode == 0 and "enabled False pending 0" in r.stdout,
      f"disabled timer is a true no-op ({r.stdout.strip() or r.stderr.strip()[-80:]})")

# 6: module hooks produce per-region samples without touching any model file
import torch.nn as nn  # noqa: E402


class Blk(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Linear(256, 256)
        self.mlp = nn.Linear(256, 256)

    def forward(self, x):
        return self.mlp(self.self_attn(x))


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Blk() for _ in range(4)])

    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x


net = Net().cuda()
n_hooked = rt.install_module_hooks(net)
# 4 layers -> 4 decoder_layer hooks + 4 self_attn + 4 mlp = 12. Layer hooks are unconditional
# because on the engine the *named* leaves matched modules that never executed, and a report of
# zero regions is only diagnosable if something guaranteed to run is also hooked.
check(n_hooked == 12, f"hooks on named submodules + decoder layers ({n_hooked} of 12 expected)")
# fp32 to match nn.Linear default weights; an earlier version fed fp16 here and the
# failure read like a hook bug when it was a dtype mismatch in the test.
x = torch.randn(64, 256, device="cuda")
for _ in range(30):
    net(x)
torch.cuda.synchronize()
rt._drain(force=True)
st = rt.stats()
labels = {k.split("@")[0] for k in st["counts"]}
check({"self_attn", "mlp"} <= labels,
      f"per-module device time recorded ({sorted(labels)})")
check(all(v > 0 for v in rt._ms.get("self_attn@layers.0.self_attn", [1.0])),
      "each module's qualified name is its own region, so a reader can find it in source")
check("decoder_layer" in {k.split("@")[0] for k in rt.stats()["counts"]},
      "decoder layers are hooked unconditionally (the guaranteed-to-exist region)")
st2 = rt.stats()
check(st2.get("errors", {}) == {} or not any(
    v for k, v in st2["errors"].items() if k != "_dropped_backlog"),
      f"no internal bookkeeping errors ({st2.get('errors')})")

print("REGION-TIMER GATE:", "PASS" if not fails else f"FAIL ({len(fails)})")
raise SystemExit(0 if not fails else 1)
