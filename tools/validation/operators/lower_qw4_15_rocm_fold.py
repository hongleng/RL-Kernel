# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Inspect the QW4-15 row fold on gfx950 without loading a GPU."""

import argparse
import hashlib
import inspect
import re
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from rl_engine.backends.rocm.norm import gated_rmsnorm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    source = Path(inspect.getfile(gated_rmsnorm))
    print(
        "triton",
        triton.__version__,
        "source_sha256",
        hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    kernel = gated_rmsnorm._rmsnorm_gated_dw_fold
    for dtype in ("fp32", "bf16"):
        signature = dict(
            zip(kernel.arg_names, ("*fp32", f"*{dtype}", "i32", "i32", "i32"), strict=True)
        )
        compiled = triton.compile(
            ASTSource(kernel, signature),
            target=GPUTarget("hip", "gfx950", 64),
            options={"num_warps": 1, "enable_fp_fusion": False},
        )
        ir = compiled.asm["llir"]
        additions = re.findall(r"^.* = fadd .*", ir, re.MULTILINE)
        assert additions and all("fadd float " in line for line in additions), additions
        assert "phi float" in ir and "br i1" in ir and "llvm.vector.reduce" not in ir
        assert '"denormal-fp-math-f32"="ieee"' in ir
        asm = compiled.asm["amdgcn"]
        assert "v_add_f32" in asm and "v_fma_f32" not in asm
        if dtype == "bf16":
            assert "v_cvt_pk_bf16_f32" in asm
        for artifact in ("ttir", "llir", "amdgcn", "hsaco"):
            content = compiled.asm[artifact]
            path = out / f"gfx950-ordered-fold-{dtype}.{artifact}"
            path.write_bytes(content if isinstance(content, bytes) else content.encode())
        print(dtype, compiled.hash, "ordered FP32 additions", len(additions))


if __name__ == "__main__":
    main()
