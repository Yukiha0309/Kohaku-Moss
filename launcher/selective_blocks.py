"""Budgeted non-reentrant activation checkpointing for MOSS joint blocks.

Keep the last whole blocks and, where only a partial block fits, keep
attention while checkpointing just the MLP. Earlier blocks retain the
trainer's own checkpoint (including its attention-replay context).
"""

from contextlib import contextmanager

import torch

MIB = 1 << 20


def choose(depth, tokens, dim, ffn, element, cap):
    if min(tokens, depth, cap) <= 0:
        return 0, False, 0
    # Upstream's saved_per_token("none") plus a margin for adapter inputs,
    # modulation, casts and per-projection state. Never count replay twice.
    unit = max(2, element) * tokens
    block = (14 * dim + 3 * ffn) * unit + 8 * MIB
    attention = 10 * dim * unit + 4 * MIB
    full = min(depth, cap // block)
    split = full < depth and cap - full * block >= attention
    return full, split, full * block + attention * int(split)


class Selective:
    def __init__(self, report):
        self.report = report
        self.cap = self.peak = 0
        self.cache = {}
        report.update(whole=0, attention=0, checkpointed=0, peakEstimateMiB=0)

    @contextmanager
    def training(self, mib):
        self.cap = int(mib * MIB)
        self.peak = 0
        try:
            yield
        finally:
            self.cap = 0
            self.cache.clear()

    def install(self):
        from kohakumoss.memory import runners
        from kohakumoss.model.block import JointBlock

        original = runners.CheckpointRunner._resolve

        def resolve(runner, index, block):
            native = original(runner, index, block)
            if not isinstance(block, JointBlock):
                return native
            if runner.mode != "block" or runner.blocks is not None:
                self.report["reason"] = "沿用原有非整层检查点配置"
                return native
            gate = block.proj["ffn_up_gate"]
            dim, ffn = gate.in_features, gate.out_features // 2
            attn, mlp = block.sub_blocks()

            def run(x, ctx):
                if (
                    not self.cap
                    or not torch.is_grad_enabled()
                    or torch.compiler.is_compiling()
                ):
                    return native(x, ctx)
                depth = len(runner._fns)
                tokens = x.numel() // dim
                key = (tokens, x.element_size(), dim, ffn, depth)
                if key not in self.cache:
                    self.cache[key] = choose(
                        depth, tokens, dim, ffn, x.element_size(), self.cap
                    )
                whole, split, reserved = self.cache[key]
                self.peak = max(self.peak, reserved)
                self.report["peakEstimateMiB"] = max(
                    self.report["peakEstimateMiB"], round(reserved / MIB, 1)
                )
                if index >= depth - whole:
                    self.report["whole"] += 1
                    return block(x, ctx)
                if split and index == depth - whole - 1:
                    self.report["attention"] += 1
                    return runner._ckpt(mlp, attn(x, ctx), ctx)
                self.report["checkpointed"] += 1
                return native(x, ctx)

            return run

        runners.CheckpointRunner._resolve = resolve
