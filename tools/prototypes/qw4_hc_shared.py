"""Throwaway arithmetic experiment. Run with python -m tools.prototypes.qw4_hc_shared."""

import argparse
import math

import torch

from rl_engine.models.qwen4 import hc
from rl_engine.ops.mhc.qwen4_hc import qwen4_hc_write_back
from rl_engine.reference.mhc.qwen4_hc import HIDDEN, write_back_vjp

EPS = 1e-6
FIELDS = ("updated", "normalized", "dResidual", "dBlock", "dGain", "dLogits", "dWeight")


def gain(logits, residual):
    if logits is None:
        return residual.new_ones(residual.shape[:2], dtype=torch.float32)
    return 2 * (logits.float() / 4).sigmoid()


def gain_vjp(dgain, alpha, logits, *, regroup=False):
    if logits is None:
        return None
    p = alpha * 0.5
    result = dgain * (0.5 * p * (1 - p)) if regroup else dgain * 0.5 * p * (1 - p)
    return result.to(logits.dtype)


def standalone(r, block, alpha):
    if not r.is_cuda or not r.numel():
        return hc._residual_update(r, block, alpha, use_triton=False)
    from rl_engine.backends.cuda.mhc.qwen4_hc import _EPILOGUE_TILE, _write_back

    packed = r.flatten(1)
    out = packed.new_empty(packed.shape)
    _write_back[(len(r), HIDDEN // _EPILOGUE_TILE)](
        packed,
        block,
        alpha,
        out,
        *packed.stride(),
        *block.stride(),
        *alpha.stride(),
        precomputed_gain=True,
    )
    return out.unflatten(1, (4, HIDDEN))


def norm_only(r, weight):
    if r.is_cuda:
        from rl_engine.backends.shared.triton.model_specific.qwen4.hc import hc_combine_norm_triton

        return hc_combine_norm_triton(r, None, None, weight, EPS)[1:]
    return hc._norm_torch(r, weight, EPS)


def reducer(r):
    if r.is_cuda:
        from rl_engine.backends.shared.triton.model_specific.qwen4.hc import hc_reduce_hidden_triton

        return hc_reduce_hidden_triton
    return hc._reduce_hidden_torch


def fused(r, block, alpha, logits, weight, dr, dy):
    inputs = tuple(x.detach().requires_grad_() for x in (r, block, alpha, weight) if x is not None)
    if block is None:
        r, weight = inputs
    else:
        r, block, alpha, weight = inputs
    updated, y = hc.hc_combine_norm(
        r,
        block,
        alpha,
        weight,
        provider="fused" if r.is_cuda else "unfused",
    )
    grads = torch.autograd.grad((updated, y), inputs, (dr, dy))
    if block is None:
        return updated, y, grads[0], None, None, None, grads[1]
    return updated, y, *grads[:3], gain_vjp(grads[2], alpha, logits), grads[3]


def split(r, block, alpha, logits, weight, dr, dy, *, variant="fixed"):
    if block is None:
        updated = r
    elif variant == "existing":
        updated = qwen4_hc_write_back(r.flatten(1), block, logits).unflatten(1, (4, HIDDEN))
    else:
        updated = standalone(r, block, alpha)
    if not r.numel():
        return (
            updated,
            torch.empty_like(r),
            torch.empty_like(r),
            None if block is None else torch.zeros_like(block),
            None if alpha is None else torch.zeros_like(alpha),
            None if logits is None else torch.zeros_like(logits),
            torch.zeros_like(weight),
        )
    y, rstd = norm_only(updated, weight)
    reduce = reducer(r)
    norm_grad, dw = hc._norm_vjp(updated, rstd, weight, dy, reduce, EPS)
    d = (dr + norm_grad.bfloat16()).float() if variant == "ordinary" else dr.float() + norm_grad
    if block is None:
        return updated, y, d.bfloat16(), None, None, None, dw
    dres, db, da = hc._residual_update_vjp(d, block, alpha, reduce)
    dl = gain_vjp(da, alpha, logits)
    if variant == "existing":
        dres, db, dl = write_back_vjp(
            d.flatten(1),
            block,
            logits,
            needs_input_grad=(True,) * 3,
        )
        dres = dres.unflatten(1, (4, HIDDEN))
        da = (d * block.float()[:, None]).sum(-1)
    elif variant == "tree":
        p, q, s, t = (d * alpha[..., None]).unbind(1)
        db = ((p + q) + (s + t)).to(block.dtype)
    return updated, y, dres, db, da, dl, dw


def raw(x):
    return x.detach().view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32)


def diff(label, a, b, oracle=None):
    mask = raw(a) != raw(b)
    if not mask.any():
        print(label, "bitwise equal")
        return
    index = tuple(mask.nonzero()[0].tolist())
    left, right = a[index].item(), b[index].item()
    width = a.element_size() * 8

    def bits(x):
        return f"0x{int(raw(x)[index]) % (1 << width):0{width // 4}x}"

    result = "" if oracle is None else f" oracle={oracle[index].item():.17g}"
    print(
        f"{label} {index} {left:g} {bits(a)} vs {right:g} {bits(b)} "
        f"abs={abs(left - right):.9g} count={int(mask.sum())}{result}"
    )


def equal(a, b, label):
    for name, x, y in zip(FIELDS, a, b, strict=True):
        if x is None or y is None:
            assert x is y, (label, name)
        else:
            assert torch.equal(raw(x), raw(y)), (label, name)


def oracle(r, block, alpha, logits, weight, dr, dy):
    # Update oracle takes the exact stored FP32 gain as input. No use of either VJP.
    x64 = r.double()
    if block is not None:
        x64 = (x64 + alpha.double()[..., None] * block.double()[:, None]).float()
    updated = x64.bfloat16()
    x = updated.double()
    inv = (x.square().mean(-1, keepdim=True) + EPS).rsqrt()
    v = x * inv
    scaled = dy.double() * (1 + weight.double())
    d = dr.double() + (scaled - v * (scaled * v).mean(-1, keepdim=True)) * inv
    y = v * (1 + weight.double())
    dw = (dy.double() * v).sum(0)
    if block is None:
        return updated, y, d, None, None, None, dw
    db = (d * alpha.double()[..., None]).sum(1)
    da = (d * block.double()[:, None]).sum(-1)
    p = None if logits is None else (logits.double() / 4).sigmoid()
    return updated, y, d, db, da, None if p is None else da * 0.5 * p * (1 - p), dw


def report_accuracy(label, outputs, target):
    errors = {}
    for name, x, y in zip(FIELDS, outputs, target, strict=True):
        if x is not None and x.numel():
            errors[name] = float((x.detach().double() - y).abs().max())
    print(label, errors)


def witnesses(device):
    r = torch.zeros(1, 4, HIDDEN, device=device, dtype=torch.bfloat16)
    b = torch.zeros_like(r[:, 0])
    logits = r.new_zeros(1, 4)
    w = r.new_zeros(4, HIDDEN, dtype=torch.float32)
    r[0, 0, 0], b[0, 0], logits[0, 0] = -2.328125, 1.9609375, 1.515625
    alpha = gain(logits, r)
    updated = hc.hc_combine_norm(r, b, alpha, w)[0]
    baseline = qwen4_hc_write_back(r.flatten(1), b, logits).unflatten(1, (4, HIDDEN))
    target = r.double() + alpha.double()[..., None] * b.double()[:, None]
    print("witness gain", alpha[0, 0].item(), hex(int(raw(alpha)[0, 0])))
    diff("A updated residual", updated, baseline, target)
    assert torch.equal(raw(updated), raw(target.float().bfloat16()))
    if device == "cpu":
        assert raw(updated)[0, 0, 0].item() % 65536 == 0xB885
        assert raw(baseline)[0, 0, 0].item() % 65536 == 0xB886

    # BF16 halfway between 1 and its successor, and halfway above the odd successor.
    r[0, 0, :2] = r.new_tensor([1, 1 + 1 / 128])
    b[0, :2] = 1 / 256
    unit = gain(None, r)
    midpoint = standalone(r, b, unit)
    assert midpoint[0, 0, :2].tolist() == [1.0, 1 + 2 / 128]
    assert torch.equal(
        raw(midpoint), raw(qwen4_hc_write_back(r.flatten(1), b).unflatten(1, (4, HIDDEN)))
    )
    print("BF16 midpoint even endpoints", midpoint[0, 0, :2].tolist())

    b.fill_(1)
    logits.zero_()
    d = r.new_zeros(r.shape, dtype=torch.float32)
    cancellation = d.new_tensor([1e8, 1, -1e8, 1])
    d[0, :, 0] = cancellation

    def da(x):
        return reducer(r)(x).squeeze(-1)

    for operand in (d, torch.stack((d, d), -1)[..., 0]):
        _, fixed, _ = hc._residual_update_vjp(operand, b, unit, reducer(r))
        _, existing, _ = write_back_vjp(operand.flatten(1), b, logits, needs_input_grad=(True,) * 3)
        p, q, s, t = operand.unbind(1)
        tree = ((p + q) + (s + t)).bfloat16()
        exact = operand.double().sum(1)
        diff("A stream fixed vs Torch", fixed, existing, exact)
        diff("B/C stream left vs tree", fixed, tree, exact)
        assert fixed[0, 0] == 1 and tree[0, 0] == 0 and exact[0, 0] == 2
    # Two other pairings distinguish accuracy from matching the existing schedule.
    for values in ([1e8, -1e8, 1, 1], [1, 1, 1e8, -1e8]):
        p, q, s, t = d.new_tensor(values).unbind()
        print(
            "stream order",
            values,
            "left",
            (((p + q) + s) + t).item(),
            "tree",
            ((p + q) + (s + t)).item(),
            "FP64",
            math.fsum(values),
        )

    d.zero_()
    d[0, 0, [0, 1, 1024, 1025]] = cancellation
    exact = d.double().sum(-1)
    diff("A hidden H2048 vs Torch", da(d), d.sum(-1), exact)
    diff("B hidden vs serial witness", da(d), d.new_tensor([[1, 0, 0, 0]]), exact)
    _, _, dl = write_back_vjp(d.flatten(1), b, logits, needs_input_grad=(True,) * 3)
    assert dl[0, 0] == 0.25
    d.zero_()
    d[0, 0, 0] = -137.5
    logits[0, 0] = 0.00152587890625
    alpha = gain(logits, r)
    _, _, dl = write_back_vjp(d.flatten(1), b, logits, needs_input_grad=(True,) * 3)
    p = (logits.double() / 4).sigmoid()
    diff(
        "gain VJP chain vs regrouped",
        dl,
        gain_vjp(da(d), alpha, logits, regroup=True),
        d.double().sum(-1) * 0.5 * p * (1 - p),
    )
    assert torch.equal(raw(dl), raw(gain_vjp(da(d), alpha, logits)))
    assert dl[0, 0] == -17.25


def compare_gpu_gain():
    from tools.prototypes.qw4_hc_gain_cuda import inline_gain

    logits = torch.linspace(-12, 12, 512, device="cuda").bfloat16().reshape(-1, 4)
    precomputed = gain(logits, logits)
    inline = inline_gain(logits)
    diff("Torch vs Triton FP32 gain", precomputed, inline, 2 * (logits.double() / 4).sigmoid())
    r = torch.full((len(logits), 4, HIDDEN), -1, device="cuda", dtype=torch.bfloat16)
    b = torch.ones_like(r[:, 0])
    existing = qwen4_hc_write_back(r.flatten(1), b, logits).unflatten(1, (4, HIDDEN))
    assert torch.equal(raw(existing), raw(standalone(r, b, inline)))
    diff(
        "Torch vs Triton gain after cancellation update",
        standalone(r, b, precomputed),
        existing,
        2 * (logits.double()[..., None] / 4).sigmoid().expand_as(r) - 1,
    )
    print("Triton materialized gain and actual inline write-back exact on gain sweep")


def fixtures(device):
    witnesses(device)
    generator = torch.Generator().manual_seed(923)

    def random(shape):
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16).to(device)

    r, b, logits = random((5, 4, HIDDEN)), random((5, HIDDEN)), random((5, 4))
    w = random((4, HIDDEN)).float() / 8
    dr, dy = random(r.shape), random(r.shape)
    args = (r, b, gain(logits, r), logits, w, dr, dy)
    reference = fused(*args)
    target = oracle(*args)
    existing = split(*args, variant="existing")
    if r.is_cuda:
        from tools.prototypes.qw4_hc_gain_cuda import inline_gain

        same_gain = inline_gain(logits)
        assert torch.equal(raw(existing[0]), raw(standalone(r, b, same_gain)))
        equal(
            fused(r, b, same_gain, *args[3:]),
            split(r, b, same_gain, *args[3:]),
            "materialized Triton gain",
        )
        print("random actual inline write-back matches materialized Triton gain; joint exact")
    tree = split(*args, variant="tree")
    for name, output in (("A standalone", existing), ("B fixed", reference), ("C tree", tree)):
        report_accuracy(name + " random FP64 max absolute errors", output, target)
    for name, a, b_out, c, exact in zip(FIELDS, existing, reference, tree, target, strict=True):
        diff("A vs B random " + name, a, b_out, exact)
        if name == "dBlock":
            diff("B vs C random " + name, b_out, c, exact)
    # Compare reduction schedules at an identical D even when A's forward diverges.
    _, rstd = norm_only(reference[0].detach(), w)
    norm_grad, _ = hc._norm_vjp(reference[0].detach(), rstd, w, dy, reducer(r), EPS)
    d = dr.float() + norm_grad
    _, b_existing, _ = write_back_vjp(d.flatten(1), b, logits, needs_input_grad=(True,) * 3)
    diff(
        "same D A vs B stream",
        b_existing,
        reference[3],
        (d.double() * args[2].double()[..., None]).sum(1),
    )
    diff(
        "same D A vs B hidden",
        (d * b.float()[:, None]).sum(-1),
        reference[4],
        (d.double() * b.double()[:, None]).sum(-1),
    )
    for name, case in (
        ("random packed", args),
        ("strided", tuple(torch.stack((x, x), -1)[..., 0] for x in args)),
        ("empty", tuple(x[:0] if i != 4 else x for i, x in enumerate(args))),
        ("unit gain update", (r, b, gain(None, r), None, w, dr, dy)),
        ("no pending", (r, None, None, None, w, dr, dy)),
    ):
        expected = fused(*case)
        equal(expected, split(*case), name)
        equal(expected, fused(*case), name + " repeat")
        print(name, "all applicable fields exact")
    one_at_a_time = []
    tree_rows = []
    for i in range(len(r)):
        case = tuple(x[i : i + 1] if j != 4 else x for j, x in enumerate(args))
        actual = split(*case)
        one_at_a_time.append(actual)
        tree_rows.append(split(*case, variant="tree")[3])
    joined = tuple(torch.cat([row[i] for row in one_at_a_time]) for i in range(6))
    # Keep FP32 per-token weight contributions and fold once in logical token order.
    dw = hc.reduce_rows_fp32(torch.stack([row[-1] for row in one_at_a_time]))
    equal(reference, (*joined, dw), "packed vs split")
    assert torch.equal(raw(torch.cat(tree_rows)), raw(tree[3]))
    print("packed vs split exact, including canonical weight fold and C dBlock")
    ordinary = split(*args, variant="ordinary")
    target = oracle(*args)
    for name, left, right, exact in zip(FIELDS, reference, ordinary, target, strict=True):
        diff("joint vs BF16 split " + name, left, right, exact)
    assert not torch.equal(raw(reference[4]), raw(ordinary[4]))
    # Preserve the published minimal fixture and run actual split autograd.
    r = torch.ones_like(r[:1])
    r[..., 0] = 0
    b = torch.zeros_like(b[:1])
    b[..., 0] = 1
    w = torch.zeros_like(w)
    dr, dy = torch.zeros_like(r), torch.zeros_like(r)
    dr[0, 0, 0], dr[0, 1, 0], dy[0, 0, 0] = 1, -1, 0.003
    alpha = gain(None, r)
    case = (r, b, alpha, None, w, dr, dy)
    joint = fused(*case)
    equal(joint, split(*case), "minimal joint witness")
    r, b = r.requires_grad_(), b.requires_grad_()
    updated = qwen4_hc_write_back(r.flatten(1), b).unflatten(1, (4, HIDDEN))
    _, y = hc.hc_combine_norm(updated, None, None, w)
    _, db = torch.autograd.grad((updated, y), (r, b), (dr, dy))
    diff("minimal joint vs actual split dBlock", joint[3], db, oracle(*case)[3])
    assert joint[3][0, 0].item() == 0.0030059814453125 and db[0, 0].item() == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        torch.__version__,
        args.device,
        torch.cuda.get_device_properties(0) if args.device == "cuda" else "",
    )
    fixtures(args.device)
    if args.device == "cuda":
        compare_gpu_gain()
