"""Budgeted checkpoint replay of the *same* MOSS attention forward.

The original forward still owns the softmax calculation. The Triton op's
three outputs are immutable values for this checkpoint invocation. Replay
feeds them into the existing autograd registration, so dQ/dK/dV are still
computed by the selected backward. No sample IDs or cross-step cache keys.
"""

import contextvars
from contextlib import contextmanager

import torch


class Reuse:
    def __init__(self, report):
        self.report = report
        report.update(stored=0, hits=0, misses=0, limited=0, peakMiB=0)
        self.context = contextvars.ContextVar("km_recompute", default=None)
        self.limit = 0
        self.live = 0
        self.frames = []
        self.active = False

    @contextmanager
    def training(self, limit):
        self.limit = limit
        self.live = 0
        self.peak = 0
        self.active = limit > 0
        try:
            yield
        finally:
            self.active = False
            for frame in self.frames:
                frame.clear()
            self.frames.clear()
            self.live = 0

    @contextmanager
    def scope(self, frame, replay):
        token = self.context.set((frame, replay))
        try:
            yield
        finally:
            self.context.reset(token)
            if replay:
                self.live -= frame.get("size", 0)
                frame.clear()

    def contexts(self):
        frame = {}
        self.frames.append(frame)
        return self.scope(frame, False), self.scope(frame, True)

    @staticmethod
    def signature(q, k, v, cu, longest, scale):
        return (
            tuple(q.shape),
            q.dtype,
            q.device,
            tuple(k.shape),
            tuple(v.shape),
            cu.data_ptr(),
            cu._version,
            cu.numel(),
            int(longest),
            float(scale),
        )

    def bind(self, native):
        def run(q, k, v, cu, longest, scale, y, m, lg):
            ctx = self.context.get()
            args = q, k, v, cu, longest, scale, y, m, lg
            if (
                not self.active
                or ctx is None
                or type(q) is not torch.Tensor
                or torch.compiler.is_compiling()
                or not q.is_cuda
                or q.dtype != torch.bfloat16
                or q.shape != k.shape
                or k.shape != v.shape
                or q.shape[-1] != 128
                or longest < 1024
            ):
                return native(*args)
            frame, replay = ctx
            # One MOSS attention operation per checkpointed block. For
            # other graphs, leave extra calls and unmatched replays alone.
            if replay:
                saved = frame.pop("saved", None)
                if saved is not None:
                    sig, parts, versions, cu_ref = saved
                    if (
                        sig == self.signature(q, k, v, cu, longest, scale)
                        and cu_ref._version == sig[6]
                        and all(
                            t._version == ver
                            and t.shape == dst.shape
                            and t.dtype == dst.dtype
                            and t.device == dst.device
                            for t, ver, dst in zip(parts, versions, (y, m, lg))
                        )
                    ):
                        with torch.no_grad():
                            for dst, src in zip((y, m, lg), parts):
                                dst.copy_(src)
                        self.report["hits"] += 1
                        return
                    self.report["misses"] += 1
                return native(*args)
            result = native(*args)
            if "seen" in frame:
                frame.pop("saved", None)
                return result
            frame["seen"] = True
            size = sum(t.numel() * t.element_size() for t in (y, m, lg))
            if size + self.live > self.limit:
                self.report["limited"] += 1
                return result
            parts = tuple(t.detach() for t in (y, m, lg))
            frame["saved"] = (
                self.signature(q, k, v, cu, longest, scale),
                parts,
                tuple(t._version for t in parts),
                cu.detach(),
            )
            frame["size"] = size
            self.live += size
            self.peak = max(self.peak, self.live)
            self.report["stored"] += 1
            self.report["peakMiB"] = max(
                self.report["peakMiB"], round(self.live / 2**20, 2)
            )
            return result

        return run

    def install(self):
        from kohakumoss.memory import runners
        from kohakumoss_kernels.backends.triton.attention import varlen

        orig = runners.CheckpointRunner._resolve
        build = varlen._build_forward

        def resolve(runner, index, block):
            normal = orig(runner, index, block)
            if runner.mode != "block" or (
                runner.blocks is not None and index not in runner.blocks
            ):
                return normal
            # Preserve the upstream thread count and profiling context.
            contexts = runners.forward_state(self.contexts)

            def checkpointed(x, ctx):
                if (
                    not self.active
                    or not torch.is_grad_enabled()
                    or torch.compiler.is_compiling()
                ):
                    return normal(x, ctx)
                return runner._ckpt(block, x, ctx, context_fn=contexts)

            return checkpointed

        def select(args, key):
            return self.bind(build(args, key))

        runners.CheckpointRunner._resolve = resolve
        varlen._build_forward = select
