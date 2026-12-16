"""Record the actual interpreter, provider, binary, and device before qualification."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig
from zoneinfo import ZoneInfo

from common import SO_SYMBOLS, load, require, save, sha, trace_kernels


def amd_sku(inventory, device_name):
    skus = set(re.findall(r"MI35[05]X", inventory.upper()))
    device_skus = set(re.findall(r"\bMI[0-9]+[A-Z]*\b", device_name.upper()))
    if not device_skus or not skus:
        devices = json.loads(inventory).get("gpu_data", [])
        require(len(devices) == 1, "expected one device in AMD SMI inventory")
        asic = devices[0]["asic"]
        require(
            (asic["vendor_id"].lower(), asic["device_id"].lower(), asic["target_graphics_version"])
            == ("0x1002", "0x75a0", "gfx950")
            and skus | device_skus <= {"MI350X"},
            "expected the MI350X PCI identity 1002:75a0 on gfx950",
        )
        return "MI350X"
    require(len(skus) == 1 and skus == device_skus, f"Torch/AMD SMI SKU mismatch: {device_name}")
    return next(iter(skus))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", choices=("10", "12", "15"))
    parser.add_argument("target", choices=("cpu", "sm90", "gfx950"))
    parser.add_argument("out", type=Path)
    native_options = parser.add_mutually_exclusive_group()
    native_options.add_argument("--native", type=Path)
    native_options.add_argument("--native-static", type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    import torch
    import triton
    import rl_engine
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    require(Path(rl_engine.__file__).resolve().is_relative_to(root), "foreign package")
    require(hasattr(ctypes.CDLL("libm.so.6"), "fmaf"), "libm fmaf missing")
    ZoneInfo("Asia/Shanghai")
    info = {
        "python": sys.version,
        "python_executable": sys.executable,
        "soabi": sysconfig.get_config_var("SOABI"),
        "libc": platform.libc_ver(),
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "torch_path": torch.__file__,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "cxx11": torch.compiled_with_cxx11_abi(),
        "triton": triton.__version__,
        "triton_path": triton.__file__,
    }
    if args.target == "sm90":
        require(torch.version.cuda == "12.6" and not torch.version.hip, "requires CUDA 12.6 Torch")
    if args.target == "gfx950":
        from triton.language.extra.hip import libdevice

        require(
            torch.version.hip and torch.version.hip.startswith("7.2") and not torch.version.cuda,
            "requires ROCm 7.2 HIP Torch",
        )
        require(
            all(hasattr(libdevice, name) for name in ("fma", "ldexp")), "HIP libdevice incomplete"
        )
        info["libdevice"] = libdevice.__file__
    if args.native or args.native_static:
        receipt = load(args.native or args.native_static)
        binary = (root / receipt["binary"]).resolve()
        require(
            binary.is_relative_to(root) and sha(binary) == receipt["sha256"],
            "SO differs from build receipt",
        )
        require(
            (
                info["soabi"],
                info["cxx11"],
                info["torch"],
                info["torch_git"],
                info["cuda"],
                info["libc"][1],
            )
            == (
                receipt["python_abi"],
                receipt["cxx11"],
                receipt["torch"],
                receipt["torch_git"],
                receipt["cuda"],
                receipt["glibc"].split()[-1],
            ),
            "native ABI fingerprint differs",
        )
        if args.native:
            require(_EXT_AVAILABLE and _C, "required native extension unavailable")
            require(Path(_C.__file__).resolve() == binary, "loaded SO differs from build receipt")
            symbols = SO_SYMBOLS if args.row == "15" else SO_SYMBOLS[:1]
            require(all(hasattr(_C, name) for name in symbols), f"missing native symbols {symbols}")
            abi = getattr(_C, "rmsnorm_gated_api_version", None)
            require(args.row != "15" or abi == 3, "gated native ABI 3 required")
            info["native"] = {
                "path": str(binary),
                "sha256": receipt["sha256"],
                "abi": abi,
                "symbols": symbols,
            }
        else:
            require(_C is None or Path(_C.__file__).resolve() == binary, "foreign native import")
            info["native_static"] = {"path": str(binary), "sha256": receipt["sha256"]}
    else:
        require(not _EXT_AVAILABLE and _C is None, "extension-free row loaded _C")
    if args.gpu:
        from torch.profiler import ProfilerActivity, supported_activities
        from triton.runtime import driver

        require(
            torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "exactly one visible GPU required",
        )
        require(
            ProfilerActivity.CUDA in supported_activities(), "Kineto device activity unavailable"
        )
        device = torch.cuda.get_device_properties(0)
        target = driver.active.get_current_target()
        if args.target == "sm90":
            inventory = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=uuid,name,driver_version,compute_cap,mig.mode.current",
                    "--format=csv,noheader",
                ],
                text=True,
            )
            fields = [f.strip() for f in inventory.strip().split(",")]
            require(
                len(fields) == 5
                and "H100" in fields[1]
                and (
                    "SXM" in fields[1] or "80GB HBM3" in fields[1] or fields[1] == "NVIDIA H100 NVL"
                )
                and "H100" in device.name
                and int(fields[2].split(".")[0]) >= 560
                and fields[3:] == ["9.0", "Disabled"]
                and (target.backend, target.arch) == ("cuda", 90),
                f"expected full H100 SXM/NVL SM90 and R560+; {inventory}",
            )
            sku = "H100"
        else:
            require(
                not os.environ.get("HSA_OVERRIDE_GFX_VERSION"), "gfx950 arch override forbidden"
            )
            inventory = subprocess.check_output(
                ["amd-smi", "static", "--asic", "--json"], text=True
            )
            sku = amd_sku(inventory, device.name)
            require(
                device.gcnArchName.split(":")[0] == "gfx950"
                and (target.backend, target.arch, target.warp_size) == ("hip", "gfx950", 64),
                f"expected MI350X/MI355X gfx950 wave64; {inventory}",
            )
        info.update(
            device=str(device),
            inventory=inventory,
            sku=sku,
            triton_target=str(target),
            kernel=platform.release(),
        )
        if args.native:
            rows = torch.tensor([[1e20], [1.0], [-1e20], [1.0]], device="cuda")
            require(
                _C.reduce_rows_fp32_left_fold(rows).item() == 1.0, "native left fold witness failed"
            )
        if args.row == "15":
            from rl_engine.runtime.registry import kernel_registry

            op = kernel_registry.get_op("gdn_gated_rmsnorm", torch.device("cuda"))
            expected = (
                ("cuda", "CudaGatedRMSNorm")
                if args.target == "sm90"
                else ("triton", "RocmGatedRMSNorm")
            )
            require((op.family, type(op).__name__) == expected, "unexpected gated runtime provider")
            provider = Path(op.provider.__file__).resolve()
            require(provider.is_relative_to(root), "foreign gated provider")
            info["provider"] = {
                "class": type(op).__name__,
                "family": op.family,
                "path": str(provider),
                "sha256": sha(provider),
            }
        save(args.out / "runtime.json", info)
        x = torch.ones(4, device="cuda")
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
        ) as profile:
            with torch.profiler.record_function("qw4-device-canary"):
                y = x + 1
            torch.cuda.synchronize()
        require(y.tolist() == [2] * 4, "device canary wrong result")
        trace = args.out / "canary.json"
        profile.export_chrome_trace(str(trace))
        require(trace_kernels(trace), "missing Kineto device kernels")
    else:
        save(args.out / "runtime.json", info)


if __name__ == "__main__":
    main()
