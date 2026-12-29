"""Fit a row's residual on its INT8 codes at load time. The file is read-only.

Each alternative includes one least-squares scale correction. Retain the
original codes if either FP32 or rounded BF16 reconstruction would regress.
The representation and the training GEMMs remain unchanged.
"""

import torch

FACTORS = (1.0, 0.985, 0.95, 0.88, 1.015)


def _error(w, pred):
    return (w - pred).square().sum(1), (w - pred.bfloat16().float()).square().sum(1)


@torch.no_grad()
def fit_rows(w, q, s):
    w = w.float()
    best = q
    scale = s
    before, bf = _error(w, q.float() * s[:, None])
    loss = before
    for fraction in FACTORS:
        start = s * fraction
        codes = (w / start[:, None]).round().clamp_(-127, 127)
        delta = ((w - codes * start[:, None]) * codes).sum(1)
        trial = start + delta / codes.square().sum(1).clamp_min(1)
        values = (w / trial[:, None]).round().clamp_(-127, 127)
        fp_err, bf_err = _error(w, values * trial[:, None])
        accept = (fp_err < loss) & (bf_err <= bf) & (trial > 0)
        best = torch.where(accept[:, None], values.to(torch.int8), best)
        scale = torch.where(accept, trial, scale)
        loss = torch.where(accept, fp_err, loss)
        bf = torch.where(accept, bf_err, bf)
    return best, scale, torch.stack((before.sum(), loss.sum(), (loss < before).sum()))


class Compensation:
    def __init__(self, report):
        self.report = report
        self.total = None
        self.fast = True
        report.update(matrices=0, rows=0)

    @torch.no_grad()
    def fit(self, w, q, s):
        if w.is_meta:
            return q, s
        result = None
        if (
            self.fast
            and w.is_cuda
            and w.is_contiguous()
            and w.shape[1] <= 8192
            and q.is_contiguous()
            and s.is_contiguous()
            and s.dtype == torch.float32
        ):
            try:
                from residual_cuda import fit

                result = fit(w, q, s)
            except Exception as exc:
                # Some Triton compilation errors do not inherit RuntimeError.
                # Only fall back for unavailable/unsupported compilation, never
                # keep training through an actual failed device operation.
                if (
                    isinstance(exc, torch.cuda.OutOfMemoryError)
                    or "CUDA error" in str(exc)
                    or not (
                        isinstance(
                            exc, (ImportError, RuntimeError, ValueError, AssertionError)
                        )
                        or type(exc).__module__.startswith("triton.")
                    )
                ):
                    raise
                self.fast = False
                self.report["fallback"] = type(exc).__name__
        if result is None:
            pieces = [
                fit_rows(a, b, c)
                for a, b, c in zip(w.split(512), q.split(512), s.split(512))
            ]
            codes, scales, stats = zip(*pieces)
            result = torch.cat(codes), torch.cat(scales), torch.stack(stats).sum(0)
        codes, scales, stats = result
        self.report["matrices"] += 1
        self.report["rows"] += w.shape[0]
        if self.total is None:
            self.total = stats.double()
        else:
            self.total.add_(stats.to(self.total))
        return codes, scales

    def finish(self):
        if self.total is not None:
            import math

            sse, fitted, changed = self.total.tolist()
            if not (math.isfinite(sse) and 0 <= fitted <= sse):
                raise ValueError("量化残差校验异常，训练已中止。")
            self.report.update(
                changed=int(changed),
                beforeSSE=sse,
                afterSSE=fitted,
                weightErrorReductionPct=round(100 * (1 - math.sqrt(fitted / sse)), 4)
                if sse
                else 0.0,
            )
            print("[Kohaku residual]", self.report, flush=True)
            self.total = None


def install(report):
    """Scope the override to this worker's DiT quantization only."""
    import importlib

    from kohakumoss.quant import convert
    from kohakumoss.quant.weights import QuantWeight

    app = importlib.import_module("kohakumoss.memory.apply")
    native = app.quantize_model

    def quantize(model, fmt, *args, **kwargs):
        if fmt != "int8" or not hasattr(model, "layers"):
            return native(model, fmt, *args, **kwargs)
        previous = convert.make_base
        current = {}
        comp = Compensation(current)

        def make(w, fmt, *a, **kw):
            base = previous(w, fmt, *a, **kw)
            if fmt == "int8" and isinstance(base, QuantWeight) and not w.is_meta:
                base.q, base.scale = comp.fit(w, base.q, base.scale)
            return base

        convert.make_base = make
        try:
            result = native(model, fmt, *args, **kwargs)
        finally:
            convert.make_base = previous
        comp.finish()
        if current["matrices"]:
            report.update(current)
        return result

    app.quantize_model = quantize
