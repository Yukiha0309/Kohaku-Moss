"""Estimate only the remaining training and preview work, never setup or queue time."""

import math
import re
import statistics
import time
from collections import deque
from pathlib import Path


def _positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


_SAMPLE = re.compile(r"generate: \d+ image\(s\) in ([\d.]+) s")
_START = re.compile(r"\[inference\.pipeline\].*?\bsampling \d+ image\(s\)")


class TrainingETA:
    def __init__(self, folder, cfg, started=None):
        self.log = Path(folder) / "log.txt"
        self.total = cfg.get("STEPS", 0)
        self.every = cfg.get("SAMPLE_EVERY", 0)
        self.started = time.time() if started is None else started
        self.step, self.changed, self.interval = 0, self.started, 1
        self.times = deque(maxlen=12)
        self.rounds, self.in_sample = (), False
        self.revision = None

    def _sampling(self):
        if not self.every or not self.log.is_file():
            return
        stamp = self.log.stat().st_mtime_ns
        if stamp == self.revision:
            return
        with self.log.open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - 262144))
            lines = f.read().decode("utf8", "replace").splitlines()
        durations, active = [], False
        for line in lines:
            if _START.search(line):
                active = True
            m = _SAMPLE.search(line)
            if m and _positive(seconds := float(m[1])):
                durations.append(seconds)
                active = False
            elif "[training.callbacks.monitor]" in line:
                active = False
        self.rounds = durations[-5:]
        self.in_sample, self.revision = active, stamp

    def estimate(self, last, now=None):
        """Accept a metrics window only once. A resumed process must earn a new rate."""
        now = time.time() if now is None else now
        n, t = last.get("step"), last.get("step_time")
        total = self.total or last.get("steps")
        if not (_positive(total) and _positive(n)) or n >= total:
            return None
        stamp = last.get("time")
        if _positive(stamp) and stamp < self.started - 1:
            return None
        if n > self.step:
            self.interval = n - self.step if self.step else 1
            self.step = n
            self.changed = min(now, stamp) if _positive(stamp) else now
            if _positive(t) and not last.get("skipped"):
                self.times.append(t)
        if len(self.times) < 2:
            return None
        self._sampling()
        # Discard the first compilation-heavy measurement. A median excludes
        # windows charged for checkpoint I/O or a preceding preview pass.
        values = list(self.times)
        rate = statistics.median(values[1:] if len(values) < 12 else values)
        left = (
            int(total // self.every - n // self.every) if _positive(self.every) else 0
        )
        preview = statistics.median(self.rounds) if self.rounds else 0
        # Do not count past the next measurement if progress stalls. During a
        # preview the log can still show the preceding train step.
        allowance = min(total - n, self.interval) * rate
        if left and n // self.every < (n + self.interval) // self.every:
            allowance += preview
        elapsed = min(max(0, now - self.changed), allowance)
        seconds = (total - n) * rate + left * preview - elapsed
        stale = now - self.changed > allowance + max(45, 3 * rate) and not (
            left and self.in_sample and not preview
        )
        if not math.isfinite(seconds) or seconds < 0 or stale or seconds > 315360000:
            return None
        return dict(
            remaining=max(1, math.ceil(seconds)),
            secondsPerStep=round(rate, 3),
            samplesLeft=left,
            sampleSeconds=round(preview, 1),
            sampling=self.in_sample,
        )

    def safe(self, last):
        # Optional telemetry must never abort a training job.
        try:
            return self.estimate(last)
        except (OSError, TypeError, ValueError, ArithmeticError, AttributeError):
            return None
