"""Optional MOSS adapter fusion, enabled after a per-job numerical/speed gate."""

import math
import re

import torch
from backward_engine import compare, faster


def bucket(m):
    return 1 << (m - 1).bit_length()


def _pattern(lyco, gain):
    if not re.search(
        r"layers_\d+_proj_(q|k|v|o|ffn_up_gate|ffn_down)$", lyco.lora_name
    ):
        return None
    d, u = lyco.lora_down.weight, lyco.lora_up.weight
    if d.ndim != 2 or u.ndim != 2 or d.shape[0] != u.shape[1]:
        return None
    if not isinstance(gain, (int, float)) or not math.isfinite(gain):
        return None
    r, k = d.shape
    if not 4 <= r <= 64 or not 0 < abs(gain) <= 64:
        return None
    return k, u.shape[0], r, float(gain)


def check(impl, runner, situ, shape, rows, generator, device):
    """Use actual selected LyCORIS dispatch, but private, nonzero leaves.
    Both forward and all four gradients must agree with the reference.
    """
    k, n, rank, gain = shape
    mlp = situ is not None

    def rand(m, p):
        t = torch.randn(m, p, dtype=torch.bfloat16, device=device, generator=generator)
        return t.mul_(0.125).requires_grad_()

    x, d, u, base = rand(rows, k), rand(rank, k), rand(n, rank), rand(rows, n)
    dy = rand(rows, n // 2 if mlp else n).detach()
    args = x, d, u, base
    if not hasattr(runner, "resolve"):
        raise ValueError("原生 LoRA 内核没有可用的择优接口")
    native = runner.resolve((x, base))

    def reference():
        value = native(args)
        return situ(value) if mlp else value

    tile = (32, 64, 4) if mlp else (32, 128, 4)

    def candidate():
        return impl.apply(*args, gain, mlp, config)

    def both(fn):
        y = fn()
        return y.detach(), *torch.autograd.grad(y, args, dy)

    expected = both(reference)
    # LyCORIS can select a single-rounding epilogue or two separate
    # projections. Test the actual path, including its dX and dDown reductions.
    for wide in (True, False):
        config = (*tile, wide, False, False)
        actual = both(candidate)
        checks = [torch.equal(a, b) for a, b in zip(expected, actual)]
        del actual
        if checks[0]:
            if not all(checks) and wide:
                config = (*tile, True, not all(checks[1:3]), not checks[3])
                actual = both(candidate)
                checks = [torch.equal(a, b) for a, b in zip(expected, actual)]
                del actual
            break
    finite = all(torch.isfinite(x).all().item() for x in expected)
    del expected
    row = dict(
        shape=[k, n, rank],
        scale=gain,
        bucket=bucket(rows),
        rows=rows,
        forward=checks[0],
        gradients=checks[1:],
        exact=all(checks) and finite,
        enabled=False,
        hits=0,
        tile=list(config),
    )
    if row["exact"]:
        # A checkpointed training block executes two forwards and one backward.
        def workload(fn):
            fn()
            both(fn)

        old, new = compare(lambda: workload(reference), lambda: workload(candidate), 3)
        row.update(native_ms=old, kernel_ms=new, enabled=faster(old, new))
    return row


class Fusion:
    def __init__(self, options, report):
        self.options = options
        self.report = report
        self.pending = {}
        self.allowed = {}
        self.active = False
        self.complete = False
        self.situ = None
        for name in ("mlp_kernel", "lora_kernel"):
            if options.get(name):
                report[name] = dict(checks=[], hits=0, fallback=0)

    def prepare(self, device):
        if self.complete:
            return
        self.complete = True
        try:
            import adapter_cuda as impl

            self.impl = impl
            if torch.cuda.get_device_capability(device)[0] < 8:
                raise RuntimeError("需要 SM80 或更高架构")
            gen = torch.Generator(device=device).manual_seed(41992)
            for (kind, shape), op in self.pending.items():
                stats = self.report[kind]
                mlp = kind == "mlp_kernel"
                if mlp and self.situ is None:
                    stats["reason"] = "未绑定 MOSS SiTU"
                    continue
                for rows in (1025, 2049, 4097, 8193):
                    if rows > self.options["fusion_tokens"]:
                        break
                    # Testing must not consume the memory required for training.
                    needed = 14 * rows * (shape[0] + shape[1]) + (512 << 20)
                    if torch.cuda.mem_get_info(device)[0] < needed:
                        torch.cuda.empty_cache()
                        if torch.cuda.mem_get_info(device)[0] < needed:
                            stats["limited"] = stats.get("limited", 0) + 1
                            continue
                    try:
                        with torch.enable_grad():
                            row = check(
                                impl,
                                op,
                                self.situ if mlp else None,
                                shape,
                                rows,
                                gen,
                                device,
                            )
                        stats["checks"].append(row)
                        if row["enabled"]:
                            self.allowed[kind, shape, row["bucket"]] = row
                    except Exception as exc:
                        # Keep local compiler paths out of shareable JSON.
                        stats["reason"] = type(exc).__name__
                        print("[Kohaku fusion]", kind, str(exc)[:320], flush=True)
                        break
        except Exception as exc:
            print("[Kohaku fusion]", type(exc).__name__, str(exc)[:320], flush=True)
            for kind in ("mlp_kernel", "lora_kernel"):
                if kind in self.report:
                    self.report[kind]["reason"] = type(exc).__name__
        finally:
            self.pending.clear()
            torch.cuda.empty_cache()
        for kind in ("mlp_kernel", "lora_kernel"):
            if kind in self.report:
                stats = self.report[kind]
                if not stats["checks"] and "reason" not in stats:
                    stats["reason"] = "没有适用的模型形状或校验显存不足"
                print(
                    "[Kohaku fusion]",
                    kind,
                    len(stats["checks"]),
                    "checks,",
                    sum(c["enabled"] for c in stats["checks"]),
                    "selected",
                    flush=True,
                )

    def selected(self, kind, shape, x):
        if (
            not self.active
            or not torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or x.ndim != 2
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or x.shape[1] != shape[0]
            or not x.is_contiguous()
            or x.shape[0] < 1025
        ):
            return None
        return self.allowed.get((kind, shape, bucket(x.shape[0])))

    def run(self, kind, layer, x, base, gain, row):
        d, u = layer.lora_down.weight.to(x.dtype), layer.lora_up.weight.to(x.dtype)
        if (
            not base.is_contiguous()
            or base.dtype != x.dtype
            or not d.is_contiguous()
            or not u.is_contiguous()
            or base.shape != (x.shape[0], u.shape[0])
            or d.shape != (u.shape[1], x.shape[1])
            or d.shape[0] != row["shape"][2]
            or u.shape[0] != row["shape"][1]
        ):
            return None
        out = self.impl.apply(
            x, d, u, base, gain, kind == "mlp_kernel", tuple(row["tile"])
        )
        row["hits"] += 1
        self.report[kind]["hits"] += 1
        return out

    def install(self):
        from kohakumoss.adapters.bind import forwards, kernel_ops
        from kohakumoss.model import opset
        from kohakumoss.training.drivers.native import NativeDriver

        bind = kernel_ops.KernelOps.lora_with_base
        wrap = forwards.with_base
        activ = opset.OpSet.bind_situ
        original = NativeDriver.run_group
        use_mlp = self.options.get("mlp_kernel")
        use_lora = self.options.get("lora_kernel")

        def adapter(ops, lyco, gamma):
            native = bind(ops, lyco, gamma)
            shape = _pattern(lyco, gamma)
            if native is None or shape is None:
                return native
            mlp = use_mlp and lyco.lora_name.endswith("_ffn_up_gate")
            if not self.complete:
                if mlp:
                    self.pending.setdefault(("mlp_kernel", shape), native)
                if use_lora:
                    self.pending.setdefault(("lora_kernel", shape), native)

            def add(pair):
                if use_lora:
                    x, base = pair
                    row = self.selected("lora_kernel", shape, x)
                    if row is not None:
                        out = self.run("lora_kernel", lyco, x, base, gamma, row)
                        if out is not None:
                            return out
                    if self.active:
                        self.report["lora_kernel"]["fallback"] += 1
                return native(pair)

            if mlp:
                add._km_gate = (lyco, shape)
            return add

        def forward(layer, op):
            fn = wrap(layer, op)
            if hasattr(op, "_km_gate"):
                fn._km_gate = op._km_gate
            return fn

        def activation(ops, lin):
            normal = activ(ops, lin)
            if getattr(normal, "func", None) is not opset._composed_situ:
                return normal
            self.situ = ops.situ_glu

            def gated(y):
                target = getattr(lin.forward, "_km_gate", None)
                if (
                    target
                    and self.active
                    and not lin._forward_hooks
                    and not lin._forward_pre_hooks
                    and not lin._backward_hooks
                    and not lin._backward_pre_hooks
                ):
                    layer, shape = target
                    row = self.selected("mlp_kernel", shape, y)
                    if row is not None:
                        base = lin._impl(lin, y)
                        out = self.run("mlp_kernel", layer, y, base, shape[3], row)
                        if out is not None:
                            return out
                if self.active:
                    self.report["mlp_kernel"]["fallback"] += 1
                return normal(y)

            return gated

        def group(driver, *args, **kwargs):
            self.prepare(driver.device)
            self.active = True
            try:
                return original(driver, *args, **kwargs)
            finally:
                self.active = False

        kernel_ops.KernelOps.lora_with_base = adapter
        if use_mlp:
            forwards.with_base = forward
            opset.OpSet.bind_situ = activation
        NativeDriver.run_group = group
