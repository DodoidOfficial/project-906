#!/usr/bin/env python3
"""Offline gate for the gfx906 all-reduce DEFAULT, no GPUs and no boot.

The default decides what every collective on every future run does, so it gets a gate
even though it is "just" an env default. The failure it guards is specific and has
already happened here in spirit: a default that lands on a kernel this fabric cannot
serve would report a spectacular speedup while returning zeros, because the low-level
all_reduce() discards the kernel's declined status.

Run:  source tools/gfx906_debian/env.sh && python3 tests/gfx906_ar_default.py
"""
import importlib
import os
import sys

fails = 0


def check(cond, msg):
    global fails
    if not cond:
        fails += 1
        print(f"  FAIL {msg}")


def reload_car():
    import vllm.distributed.device_communicators.custom_all_reduce as car
    return importlib.reload(car)


# ---- 1. the default names the two-shot, and only when nothing was named ----
os.environ.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)
os.environ["VLLM_GFX906_CUSTOM_AR"] = "1"
car = reload_car()
got = car.apply_gfx906_pull_default(True)
check(got == "2stage_pull_fused", f"unset algo must default to the shipping kernel, got {got!r}")
check(os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] == "2stage_pull_fused",
      "and it must actually land in the environment: the C++ side reads it per call")
check(car.gfx906_pull_ar_selected(),
      "after defaulting, the pull path must be selected -- otherwise the default was "
      "written down and then ignored")

# ---- 2. an explicit choice is never overwritten ----
for want in ("1stage_pull", "1stage", "2stage", "2stage_pull", "2stage_pull_fused"):
    os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = want
    car = reload_car()
    check(car.apply_gfx906_pull_default(True) is None,
          f"a caller who named {want} must keep it")
    check(os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] == want,
          f"{want} was overwritten in the environment")

# ---- 3. the generic kernels are NOT the pull family ----
os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = "1stage"
car = reload_car()
check(not car.gfx906_pull_ar_selected(),
      "1stage (generic) must not count as pull family: it pushes, and this 2-hop PCIe "
      "mesh cannot order those stores (see docs/gfx906/glm53-flash.md)")
os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = "2stage"
car = reload_car()
check(not car.gfx906_pull_ar_selected(), "2stage (generic) likewise")
check("twoshot" not in car.PULL_ALGOS,
      "'twoshot' must name exactly one kernel -- the generic one -- so nobody asking "
      "for the safe kernel by that name silently gets the unsafe one")

# ---- 4. the flag off means RCCL, not "flag off but algo set" ----
os.environ.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)
car = reload_car()
check(car.apply_gfx906_pull_default(False) is None,
      "VLLM_GFX906_CUSTOM_AR=0 must not name an algo behind the caller's back")
check("VLLM_CUSTOM_ALLREDUCE_ALGO" not in os.environ,
      "and must not leave one set, which would half-enable the path")
check(not car.gfx906_pull_ar_selected(),
      "with the flag off, nothing custom is selected (escape hatch works)")

# ---- 5. the default must not be the payload-starved kernel ----
os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = car.DEFAULT_PULL_ALGO
car = reload_car()
check(car.DEFAULT_PULL_ALGO in car.PULL_2SHOT_ALGOS,
      f"default {car.DEFAULT_PULL_ALGO} must be the two-shot family, whose ceiling is "
      f"{car.PULL_2SHOT_MAX_PAYLOAD_BYTES} B not {car.PULL_MAX_PAYLOAD_BYTES} B")
check(car.PULL_2SHOT_MAX_PAYLOAD_BYTES > car.PULL_MAX_PAYLOAD_BYTES,
      "the two ceilings must differ, or the per-algo split is decorative")
check(car.PULL_REGIONS == 4,
      "the two-shot needs A0 A1 B0 B1; if the allocation shrank the kernel would write "
      "outside its staging area and the gate would not catch it until a replay hung")


# ---- 6. the ceiling actually follows the algo ----
class _Stub:
    """Enough of CustomAllreduce for should_custom_ar(), which is the whole decision."""
    disabled = False
    counter = 0
    world_size = 8
    fully_connected = False
    max_size = 8 << 20
    ptr = 0
    free_version = -1

    def should_custom_ar(self, inp):
        return car.CustomAllreduce.should_custom_ar(self, inp)


import torch  # noqa: E402

stub = _Stub()


def accepts(nbytes):
    t = torch.empty(nbytes // 2, dtype=torch.float16)  # CPU tensor: only .nbytes is used
    return bool(stub.should_custom_ar(t))


for algo, cases in (
    ("2stage_pull", [(8 * 1024, True), (24 * 1024, True), (96 * 1024, True),
                     (128 * 1024, True), (256 * 1024, False)]),
    ("1stage_pull", [(8 * 1024, True), (24 * 1024, True), (64 * 1024, False)]),
    ("1stage", [(24 * 1024, False)]),   # generic, non-connected mesh: declines entirely
):
    os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = algo
    car = reload_car()
    for nbytes, want in cases:
        got = accepts(nbytes)
        check(got == want,
              f"{algo}: {nbytes // 1024} kB -> custom={got}, expected {want}")

# ---- 7. the END-TO-END ordering case, which is the one a unit test of the helper
# cannot see. ParallelConfig's validator calls use_custom_allreduce() and, if it says
# False, sets disable_custom_all_reduce=True for the whole run -- and it fires BEFORE
# VllmConfig.__post_init__ reaches check_and_update_config. Defaulting the algo in
# check_and_update_config therefore defaulted nothing on the default path: a bare
# use_custom_allreduce() with the algo unset returned False. The served window could not
# have caught this, because its arms named the algo explicitly.
os.environ.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)
os.environ.pop("VLLM_GFX906_CUSTOM_AR", None)
car = reload_car()
from vllm.platforms import current_platform  # noqa: E402

if "gfx906" not in str(getattr(current_platform, "get_device_capability",
                               lambda: (0, 0))()):
    pass
_gcn = ""
try:
    import vllm.platforms.rocm as _r
    _gcn = _r._GCN_ARCH
except Exception:  # pragma: no cover
    pass
if "gfx906" in _gcn:
    ok = current_platform.use_custom_allreduce()
    check(ok is True,
          "with NO env set, a gfx906 box must get the custom path: the default is inert "
          "if anything resolves the algo after this call, and the run then silently "
          "disables custom all-reduce")
    check(os.environ.get("VLLM_CUSTOM_ALLREDUCE_ALGO") == "2stage_pull_fused",
          "and the call that grants the path is the call that names the kernel")
    # The generic kernels must stay unreachable even with the flag defaulted on.
    os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = "1stage"
    car = reload_car()
    check(current_platform.use_custom_allreduce() is False,
          "1stage on a non-fully-connected mesh must NOT be granted: it declines inside "
          "the kernel and the status is discarded, which reads as a huge speedup with "
          "all-zero sums")
    os.environ.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)
    os.environ["VLLM_GFX906_CUSTOM_AR"] = "0"
    car = reload_car()
    check(current_platform.use_custom_allreduce() is False,
          "flag off must stay off even though the flag's default is on")
    os.environ.pop("VLLM_GFX906_CUSTOM_AR", None)
else:
    print(f"  note: arch {_gcn!r} is not gfx906, ordering case skipped")

os.environ.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)
print()
if fails:
    print(f"AR-DEFAULT GATE: FAIL ({fails})")
    if __name__ == "__main__":
        raise SystemExit(1)
    # A red gate must FAIL the run, not abort it: SystemExit during collection
    # is an INTERNALERROR that swallows every other gate's result, so a real
    # failure here used to look like "the suite would not run".
    raise AssertionError("AR-DEFAULT gate failed: {fails}")
print("AR-DEFAULT GATE: PASS")


def test_gfx906_ar_class_shape_after_spin_counter_insertion():
    """An anchor-based insertion once silently moved ``@contextmanager`` off ``capture``
    and onto the method inserted above it -- which turned ``pull_spin_stats()`` into a
    context manager AND broke every ``with ca.capture():`` in the tree. Nothing in the
    unit tests called capture() as a context manager, so only a live 8-rank run would
    have noticed. Assert the class shape directly; do not rely on the anchor being right.
    """
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    assert hasattr(CustomAllreduce.capture, "__wrapped__"), (
        "CustomAllreduce.capture is no longer @contextmanager-wrapped; graph capture "
        "callers use it as 'with ca.capture():' and would raise AttributeError/TypeError."
    )
    assert not hasattr(CustomAllreduce.pull_spin_stats, "__wrapped__"), (
        "pull_spin_stats is contextmanager-wrapped, i.e. it returns a CM instead of the "
        "stats dict -- the exact defect this test exists to catch."
    )
    import inspect

    assert "reset" in inspect.signature(CustomAllreduce.pull_spin_stats).parameters
    mod = inspect.getmodule(CustomAllreduce)
    names = mod._PSTAT_NAMES
    # 16 fields: the per-collective counters were added because *_launches count BLOCKS
    # (blocks/collective ~4 at decode payloads) and a per-step figure derived from them was
    # off by that factor. Assert the collective fields exist so nobody re-derives counts.
    assert len(names) == 16, names
    for f in ("a_collectives", "b_collectives", "c_collectives"):
        assert f in names, f
    for f in ("a_peerwait", "b_peerwait", "c_peerwait"):
        assert f in names, f
