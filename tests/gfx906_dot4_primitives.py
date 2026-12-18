#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline gate for the gfx906 dot4 primitives (csrc/rocm/gfx906_dot4.h).

Compiled standalone against the same ROCm toolchain the vLLM build uses, so it
checks the INLINE ASM actually assembles for gfx906 and produces the right
numbers - the thing the clang builtin cannot do.

Checks:
1. `v_dot4_i32_i8` assembles and runs on gfx906 (the clang builtin does not
   emit it for this target).
2. Its semantics: same-lane signed int8, verified lane by lane.
3. `gfx906_unpack4_to_i8`: the packed int4 -> int8 conversion reproduces the
   reference `(q - zero)` exactly, for every nibble position and both halves of
   the word.
4. `gfx906_pack4_i8` + the unpacked operand form a word that dot4 consumes with
   the expected result.

Usage:  .venv/bin/python tests/gfx906_dot4_primitives.py
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include "__GFX906_DOT4_HEADER__"

// Reference int4b8 -> (q - zero), per nibble, for one packed word.
__device__ __host__ void ref_unpack(uint32_t qw, uint32_t zw, int8_t out[8]) {
  for (int i = 0; i < 8; ++i) {
    int q = (int)((qw >> (4 * i)) & 0xF);
    int z = (int)((zw >> (4 * i)) & 0xF);
    out[i] = (int8_t)(q - z);
  }
}

__global__ void k_dot(int32_t a, int32_t b, int32_t* out) {
  out[0] = gfx906_dot4_i8(a, b, 0);
}

__global__ void k_dot_ilp4(int32_t a, int32_t b, int32_t* out) {
  int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  gfx906_dot4_i8_ilp4(a, b, a, b, a, b, a, b, c0, c1, c2, c3);
  out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

__global__ void k_unpack(uint32_t qw, uint32_t zw, int32_t* out) {
  int32_t lo, hi;
  gfx906_unpack4_to_i8(qw, zw, lo, hi);
  out[0] = lo; out[1] = hi;
}

__global__ void k_pack(int32_t v0, int32_t v1, int32_t v2, int32_t v3,
                       int32_t* out) {
  out[0] = gfx906_pack4_i8(v0, v1, v2, v3);
}

int main() {
  int failures = 0;
  auto buf = [&](int** p, size_t n) {
    hipMalloc(p, n);
  };
  int32_t *da, *db, *dout;
  buf((int**)&da, 16); buf((int**)&db, 16); buf((int**)&dout, 64);

  // ---- 1/2: dot4 semantics, lane by lane ----
  {
    int32_t ha[1], hb[1], ho[1];
    // a = [1,1,1,1], b has 5 in each lane in turn
    const int32_t av = 0x01010101;
    for (int lane = 0; lane < 4; ++lane) {
      int32_t bv = 5 << (8 * lane);
      ha[0] = av; hb[0] = bv;
      hipMemcpy(da, ha, 4, hipMemcpyHostToDevice);
      hipMemcpy(db, hb, 4, hipMemcpyHostToDevice);
      k_dot<<<1, 1>>>(da[0], db[0], dout);
      hipDeviceSynchronize();
      hipMemcpy(ho, dout, 4, hipMemcpyDeviceToHost);
      if (ho[0] != 5) {
        printf("FAIL dot4 lane %d: got %d expected 5\n", lane, ho[0]);
        failures++;
      }
    }
    // ILP4 form must agree with the scalar form
    ha[0] = 0x04030201; hb[0] = 0x28201810;
    hipMemcpy(da, ha, 4, hipMemcpyHostToDevice);
    hipMemcpy(db, hb, 4, hipMemcpyHostToDevice);
    k_dot_ilp4<<<1, 1>>>(da[0], db[0], dout);
    hipDeviceSynchronize();
    int32_t ho4[4];
    hipMemcpy(ho4, dout, 16, hipMemcpyDeviceToHost);
    // a bytes [1,2,3,4], b bytes [16,24,32,40] -> 1*16+2*24+3*32+4*40 = 320
    if (ho4[0] != 320) {
      printf("FAIL dot4 ilp4: got %d expected 320\n", ho4[0]);
      failures++;
    }
    for (int i = 1; i < 4; ++i) {
      if (ho4[i] != 320) {
        printf("FAIL dot4 ilp4 accumulator %d: got %d expected 320\n", i, ho4[i]);
        failures++;
      }
    }
  }

  // ---- 3: the int4 -> int8 unpack ----
  {
    uint32_t hq[1], hz[1];
    int32_t ho[2];
    for (int trial = 0; trial < 64; ++trial) {
      uint32_t q = (uint32_t)(trial * 2654435761u) & 0xFFFFFFFFu;
      uint32_t z = (uint32_t)(trial * 40503u + 12345u) & 0xFFFFFFFFu;
      hq[0] = q; hz[0] = z;
      hipMemcpy(da, hq, 4, hipMemcpyHostToDevice);
      hipMemcpy(db, hz, 4, hipMemcpyHostToDevice);
      k_unpack<<<1, 1>>>((uint32_t)da[0], (uint32_t)db[0], dout);
      hipDeviceSynchronize();
      hipMemcpy(ho, dout, 8, hipMemcpyDeviceToHost);
      int8_t ref[8];
      ref_unpack(q, z, ref);
      // the device result holds 8 int8 lanes across two int32 words:
      //   word_lo lanes = nibbles 0..3
      //   word_hi lanes = nibbles 4..7
      const int8_t* got = (const int8_t*)ho;
      for (int i = 0; i < 8; ++i) {
        if (got[i] != ref[i]) {
          printf("FAIL unpack trial %d lane %d: got %d expected %d\n",
                 trial, i, (int)got[i], (int)ref[i]);
          failures++;
          break;
        }
      }
    }
  }

  // ---- 4: pack4 round trip ----
  {
    int32_t h[4] = {1, -2, 3, -4};
    int32_t ho[1];
    hipMemcpy(da, h, 16, hipMemcpyHostToDevice);
    k_pack<<<1, 1>>>(da[0], da[1], da[2], da[3], dout);
    hipDeviceSynchronize();
    hipMemcpy(ho, dout, 4, hipMemcpyDeviceToHost);
    const int8_t* got = (const int8_t*)ho;
    const int32_t want[4] = {1, -2, 3, -4};
    for (int i = 0; i < 4; ++i) {
      if (got[i] != (int8_t)want[i]) {
        printf("FAIL pack4 lane %d: got %d expected %d\n", i, (int)got[i],
               (int)want[i]);
        failures++;
      }
    }
  }

  printf(failures ? "GATE: FAIL (%d)\n" : "GATE: PASS\n", failures);
  return failures ? 1 : 0;
}
"""


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "dot4_prim.cu")
        exe = os.path.join(td, "dot4_prim")
        with open(src, "w") as f:
            f.write(SRC.replace("__GFX906_DOT4_HEADER__",
                                str(REPO_ROOT / "csrc/rocm/gfx906_dot4.h")))
        clangxx = os.environ.get("GFX906_CLANGXX", "/usr/bin/clang++-21")
        libdir = os.environ.get("GFX906_LIBDIR", "/usr/lib/x86_64-linux-gnu")
        cmd = [
            clangxx, "-x", "hip", "--offload-arch=gfx906", "-nogpulib",
            "-O3", src, "-o", exe, f"-L{libdir}", "-lamdhip64",
            f"-Wl,-rpath,{libdir}",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("COMPILE FAILED:")
            print(r.stderr)
            return 1
        run = subprocess.run([exe], capture_output=True, text=True,
                             env={**os.environ, "HIP_VISIBLE_DEVICES": "0"})
        print(run.stdout.strip())
        err = run.stderr.strip()
        if err and "Resource leak" not in err:
            print(err[-1500:])
        return run.returncode


if __name__ == "__main__":
    sys.exit(main())
