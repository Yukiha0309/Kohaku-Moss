"""Sparse CUDA-event samples of actual copy stalls for the joint controller."""

import torch


class TransferBudget:
    def __init__(self, report):
        self.stats = report
        self.pending = None
        self.active = None
        self.ratio = 0.0
        self.samples = 0
        self.tick = 0

    def reset(self):
        self.pending = self.active = None
        self.ratio = 0.0
        self.samples = self.tick = 0

    def observe(self, elapsed, wait, size):
        if elapsed <= 0 or size <= 0:
            return
        sample = min(1.0, max(0.0, wait / elapsed))
        self.ratio = (self.ratio * 0.6 + sample * 0.4) if self.samples else sample
        self.samples += 1
        self.stats.update(
            waitPct=round(100 * self.ratio, 2),
            waitMs=round(wait, 2),
            sampledGB=round(size / 1e9, 3),
            transferSamples=self.stats.get("transferSamples", 0) + 1,
        )

    def read(self):
        if self.pending is None:
            return
        start, end, waits, size = self.pending
        if not end.query():
            return
        self.pending = None
        wait = sum(a.elapsed_time(b) for a, b in waits)
        self.observe(start.elapsed_time(end), wait, size)

    def begin(self, ring, device):
        from kohakumoss_common.calls import nothing

        self.tick += 1
        # Skip the cold-start fill of the ring; never steal an active
        # profiler's events. No extra device synchronization in the loop.
        if not ring or self.pending or self.tick % 8 != 2:
            return
        timer = ring.copier.timer
        if (
            not timer.streamed
            or timer._stamp is not nothing
            or timer.copies
            or timer.waits
        ):
            return
        start = torch.cuda.Event(enable_timing=True)
        start.record(torch.cuda.current_stream(device))
        self.active = (timer, start, ring.stats["bytes_h2d"])
        timer.set(True)

    def end(self, device):
        if self.active is None:
            return
        timer, start, mark = self.active
        self.active = None
        timer.set(False)
        end = torch.cuda.Event(enable_timing=True)
        end.record(torch.cuda.current_stream(device))
        self.pending = (start, end, list(timer.waits), timer.stats["bytes_h2d"] - mark)
        timer.copies.clear()
        timer.waits.clear()

    def quota(self, attention, retained):
        # Recompute has a lower marginal cost on a transfer-bound step.
        # Reclaim at most half of the replay space, keep the safety reserve.
        tax = min(0.5, max(0.0, (self.ratio - 0.035) * 2.0))
        return round(attention * (1 - tax)), round(retained * (1 - tax))
