"""Process-scoped dispatch. A failed probe leaves the upstream backend intact."""

import atexit
import json
import math
import statistics
from pathlib import Path

import torch

FUSED_CONFIG = dict(BM=16, BN=128, warps=8, stages=2)


def faster(old, new):
    return math.isfinite(old) and 0 < new < old * 0.97


def compare(original, candidate, repeat):
    """Interleave the two implementations. Ignore the compilation/warmup pair."""
    samples = [[], []]
    for i in range(8):
        for j in (i % 2, 1 - i % 2):
            f = (original, candidate)[j]
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(repeat):
                f()
            end.record()
            end.synchronize()
            if i:
                samples[j].append(start.elapsed_time(end) / repeat)
    return list(map(statistics.median, samples))


def probe_mm(impl, native, shape, gen):
    k, n = shape
    g = torch.randint(
        -127, 128, (4105, k), dtype=torch.int8, device="cuda", generator=gen
    )
    w = torch.randint(-127, 128, (k, n), dtype=torch.int8, device="cuda", generator=gen)
    scale = torch.rand(4105, device="cuda", generator=gen)

    def reference():
        return native.epilogue(
            native.int_mm(g, native.col_major(w)), scale, None, None, 0, torch.bfloat16
        )

    def candidate():
        return impl.product(g, w, scale, impl.CONFIGS[shape])

    exact = torch.equal(reference(), candidate())
    old, new = compare(reference, candidate, 4)
    return dict(
        shape=list(shape),
        exact=exact,
        native_ms=old,
        kernel_ms=new,
        enabled=exact and faster(old, new),
    )


def install_mm(report):
    import backward_mm as impl

    from kohakumoss_kernels.backends.triton import int8
    from kohakumoss_kernels.int8 import op

    gen = torch.Generator(device="cuda").manual_seed(1759)
    allowed = {}
    for shape in impl.CONFIGS:
        row = probe_mm(impl, int8, shape, gen)
        report["checks"].append(row)
        if row["enabled"]:
            row["hits"] = 0
            allowed[shape] = row
    fwd, native = op._LAUNCHERS["triton"]
    dev = torch.cuda.current_device()

    def dgrad(dy, w, scale, group, mode):
        shape = tuple(w.shape)
        if (
            shape in allowed
            # Upstream input_grad has already entered on_device(dy.device).
            and dy.device.index == dev
            and impl.eligible(dy, w, scale, group, mode)
        ):
            g, steps = int8.quant_rows(dy, scale, 0)
            dx = impl.product(g, w, steps, impl.CONFIGS[shape])
            report["hits"] += 1
            allowed[shape]["hits"] += 1
            return dx
        report["fallback"] += 1
        return native(dy, w, scale, group, mode)

    if allowed:
        op.register_launchers("triton", fwd, dgrad)


def relative_errors(actual, ref):
    return [
        float((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-20))
        for x, y in zip(actual, ref)
    ]


def acceptable(errors):
    return len(errors) == 3 and all(
        math.isfinite(e) and 0 <= e <= 0.0002 for e in errors
    )


def probe_attention(impl, va):
    # One long sequence with both query and key tail tiles. Use the trainer's
    # own forward exactly once, so both backward paths see the same statistics.
    gen = torch.Generator(device="cuda").manual_seed(184)
    n, h = 4105, 24
    q, k, v, dy = [
        torch.randn(n, h, 128, dtype=torch.bfloat16, device="cuda", generator=gen)
        for _ in range(4)
    ]
    y = torch.empty_like(q)
    m, lg, delta = [
        torch.empty(h, n, device="cuda", dtype=torch.float32) for _ in range(3)
    ]
    cu = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    scale = 128**-0.5
    va._run_fwd(dict(BM=128, BN=32, warps=4, stages=2), q, k, v, cu, n, scale, y, m, lg)
    a = q, k, v, dy, m, lg, delta, cu, n, scale, y
    ref = [torch.empty_like(q) for _ in range(3)]
    got = [torch.empty_like(q) for _ in range(3)]

    def reference():
        va._run_fused(FUSED_CONFIG, a, *ref)

    def candidate():
        impl.run(a, *got, impl.CONFIG)

    reference()
    candidate()
    errors = relative_errors(got, ref)
    valid = acceptable(errors)
    old, new = compare(reference, candidate, 3)
    return dict(
        shape=[n, h, 128],
        errors=errors if all(map(math.isfinite, errors)) else None,
        native_ms=old,
        kernel_ms=new,
        enabled=valid and faster(old, new),
    )


def install_attention(report):
    import backward_attn as impl

    from kohakumoss_kernels.backends.triton.attention import varlen as va

    if torch.are_deterministic_algorithms_enabled():
        report["reason"] = "确定性模式"
        return
    check = probe_attention(impl, va)
    report["checks"].append(check)
    if not check["enabled"]:
        return
    build = va._build_backward
    dev = torch.cuda.current_device()

    def select(a, key, dq, dk, dv):
        native = build(a, key, dq, dk, dv)
        # Keep distinct strategies chosen by the upstream autotuner. Our
        # launch-time comparison only covered the fused preset above.
        preset = getattr(native, "func", None) is va._run_fused and getattr(
            native, "args", None
        ) == (FUSED_CONFIG,)

        def execute(args, x, y, z):
            q = args[0]
            if (
                preset
                and q.device.index == dev
                and type(q) is torch.Tensor
                and not torch.compiler.is_compiling()
                and impl.eligible(args)
                and all(
                    t.shape == q.shape
                    and t.device == q.device
                    and t.dtype == q.dtype
                    and t.is_contiguous()
                    for t in (x, y, z)
                )
            ):
                with torch.cuda.device(q.device):
                    impl.run(args, x, y, z, impl.CONFIG)
                report["hits"] += 1
                return
            report["fallback"] += 1
            return native(args, x, y, z)

        return execute

    va._build_backward = select


@torch.no_grad()
def install(folder, info):
    report = {}
    dest = Path(folder) / "backward.json"

    def save():
        dest.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")

    for key, fn in (("dx_kernel", install_mm), ("attn_grad", install_attention)):
        if not info.get(key):
            continue
        entry = report[key] = dict(checks=[], hits=0, fallback=0)
        try:
            if (
                not torch.cuda.is_available()
                or torch.cuda.get_device_capability()[0] < 8
            ):
                raise RuntimeError("CUDA sm80+ required")
            fn(entry)
        except Exception as exc:
            for row in entry["checks"]:
                row["enabled"] = False
            entry["reason"] = type(exc).__name__
            print("[Kohaku backward] native fallback:", str(exc)[:300], flush=True)
        print("[Kohaku backward]", key, entry, flush=True)
    torch.cuda.empty_cache()
    save()
    atexit.register(save)
