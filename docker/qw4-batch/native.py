"""Use the frozen build configuration with Task19's build-only SM90 device answers."""

import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys
import sysconfig
from unittest.mock import patch

from common import BASE_IMAGES, SOURCES, git, require, save, sha


def output(*command):
    return subprocess.check_output(command, text=True).strip()


def configure(source):
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    require(
        torch.version.cuda == "12.6" and not torch.version.hip and CUDA_HOME,
        "CUDA 12.6 devel required",
    )
    require(not torch.cuda.is_available(), "use the build-only entrypoint without a visible GPU")
    stub = Path(CUDA_HOME) / "lib64/stubs"
    require((stub / "libcuda.so").is_file(), "CUDA driver stub missing")
    for key in list(os.environ):
        if key.startswith(
            ("KERNEL_ALIGN_", "FUSED_LOGP_", "DETERMINISTIC_LOGP_", "CMAKE_", "TORCH_")
        ):
            del os.environ[key]
    for key in (
        "CC",
        "CXX",
        "CFLAGS",
        "CXXFLAGS",
        "LDFLAGS",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
    ):
        os.environ.pop(key, None)
    env = {
        "TORCH_CUDA_ARCH_LIST": "9.0",
        "CUDA_HOME": CUDA_HOME,
        "CXX": "g++",
        "CC": "gcc",
        "MAX_JOBS": "2",
        "RL_KERNEL_REQUIRE_EXT": "1",
        "LIBRARY_PATH": str(stub),
    }
    os.environ.update(env)
    sys.path.insert(0, str(source))
    return torch, env


def build(row, out, plan, baseline):
    source = Path.cwd()
    head, base, tree, _ = SOURCES[row]
    if baseline:
        require(row == "15", "baseline mode is only for QW4-15")
        head, tree = base, "840e70930ffcba43c99699a40bdde46260264284"
    require(
        git(source, "rev-parse", "HEAD") == head
        and git(source, "rev-parse", "HEAD^{tree}") == tree,
        "wrong build source",
    )
    require(not git(source, "status", "--porcelain=v1", "--ignored"), "build requires clean source")
    torch, env = configure(source)
    out.mkdir(parents=True)
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
    ):
        from build_tools.extensions import get_extensions

        (extension,) = get_extensions()
        require(extension.name == "rl_engine._C", "missing required extension")
        flags = extension.extra_compile_args
        require("-gencode=arch=compute_90,code=sm_90" in flags["nvcc"], "wrong CUDA architecture")
        require(
            all("fast_math" not in flag for group in flags.values() for flag in group),
            "fast math enabled",
        )
        receipt = {
            "head": head,
            "base": base,
            "tree": tree,
            "base_image": BASE_IMAGES["sm90"],
            "builder_sha256": sha(__file__),
            "env": env,
            "compile": flags,
            "link": extension.extra_link_args,
            "translation_units": extension.sources,
            "torch": torch.__version__,
            "torch_git": torch.version.git_version,
            "cuda": torch.version.cuda,
            "python_abi": sysconfig.get_config_var("SOABI"),
            "cxx11": torch.compiled_with_cxx11_abi(),
            "nvcc": output("nvcc", "--version"),
            "gcc": output("g++", "--version"),
            "glibc": output("getconf", "GNU_LIBC_VERSION"),
        }
        save(out / "build-plan.json", receipt)
        if plan:
            return
        sys.argv = ["setup.py", "build_ext", "--inplace"]
        with (out / "build.log").open("w") as log:
            stdout, stderr = os.dup(1), os.dup(2)
            try:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
                runpy.run_path("setup.py", run_name="__main__")
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(stdout, 1)
                os.dup2(stderr, 2)
                os.close(stdout)
                os.close(stderr)
                if sys.exc_info()[0]:
                    subprocess.run(["tail", "-n", "80", str(out / "build.log")], check=False)
    (binary,) = (source / "rl_engine").glob("_C*.so")
    arch = output("cuobjdump", "--list-elf", str(binary))
    require("sm_90" in arch, "SM90 ELF is missing")
    save(
        out / "build.json",
        receipt
        | {
            "binary": str(binary.relative_to(source)),
            "elf": arch,
            "sha256": sha(binary),
            "build_log_sha256": sha(out / "build.log"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", choices=("12", "15"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    build(args.row, args.out.resolve(), args.plan, args.baseline)
