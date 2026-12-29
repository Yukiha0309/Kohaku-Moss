"""Bounded feedback on top of the trainer's own per-group LR schedule."""

import math
from statistics import median


class Feedback:
    def __init__(self, window, floor, warmup):
        self.window = window
        self.floor = floor
        self.warmup = warmup
        self.step = 0
        self.factor = 1.0
        self.losses = []
        self.norms = []
        self.reference = None
        self.stale = 0

    def adjust(self, factor, why):
        value = min(1.0, max(self.floor, factor))
        if value == self.factor:
            return None
        self.factor = value
        return why

    def observe(self, loss, norm, ok):
        self.step += 1
        if self.step <= self.warmup:
            return None
        if not ok or not (math.isfinite(loss) and math.isfinite(norm)):
            self.losses.clear()
            self.norms.clear()
            self.reference = None
            self.stale = 0
            return self.adjust(self.factor * 0.5, "跳步保护")
        self.losses.append(loss)
        self.norms.append(norm)
        if len(self.losses) < self.window:
            return None
        level = median(self.losses)
        scatter = median(abs(v - level) for v in self.losses)
        grad = median(self.norms)
        self.losses.clear()
        self.norms.clear()
        prev, self.reference = self.reference, (level, scatter, grad)
        if prev is None:
            return None
        # Diffusion losses are noisy. A single outlier cannot trigger a
        # decrease. Require a change larger than the window's typical noise.
        base, noise, prev_grad = prev
        margin = max(
            abs(base) * 0.02, (noise + scatter) / math.sqrt(self.window), 1.0e-12
        )
        if level > base + margin and grad > max(1e-10, prev_grad * 1.6):
            self.stale = 0
            return self.adjust(self.factor * 0.75, "损失与梯度同步升高")
        if level < base - margin:
            self.stale = 0
            return self.adjust(self.factor + 0.05, "损失回落")
        self.stale += 1
        if self.stale >= 2:
            self.stale = 0
            return self.adjust(self.factor * 0.85, "连续两个窗口未见明显改善")
        return None

    def state(self):
        return dict(
            step=self.step,
            factor=self.factor,
            losses=list(self.losses),
            norms=list(self.norms),
            reference=self.reference,
            stale=self.stale,
            window=self.window,
            warmup=self.warmup,
            floor=self.floor,
        )

    def restore(self, data):
        if (self.window, self.warmup, self.floor) != (
            data["window"],
            data["warmup"],
            data["floor"],
        ):
            raise ValueError("恢复训练时学习率反馈参数必须与检查点一致。")
        if (
            not self.floor <= data["factor"] <= 1
            or len(data["losses"]) >= self.window
            or len(data["norms"]) != len(data["losses"])
        ):
            raise ValueError("学习率反馈检查点无效。")
        for k in ("step", "factor", "losses", "norms", "reference", "stale"):
            setattr(self, k, data[k])


def connect(bundle, policy, report):
    old_step = bundle.step
    save, load = bundle.state_dict, bundle.load_state_dict
    report.update(
        window=policy.window,
        floor=policy.floor,
        warmup=policy.warmup,
        changes=0,
        events=[],
        factor=1.0,
    )

    def set_rates():
        # AnySchedule writes the base rates at every step. Only multiply
        # those fresh rates, never the feedback-adjusted previous rates.
        groups = bundle.optimizer.param_groups
        rates = bundle.schedule.get_last_lr()
        if len(groups) != len(rates):
            raise ValueError("学习率计划与优化器参数组不匹配。")
        for g, base in zip(groups, rates):
            g["lr"] = float(base) * policy.factor
        report.update(
            step=policy.step, base=float(rates[0]), factor=policy.factor, next=bundle.lr
        )

    def step():
        report["used"] = bundle.lr
        ok = old_step()
        why = policy.observe(bundle.last_loss, bundle.last_norm, ok)
        set_rates()
        if why:
            item = dict(
                step=policy.step, reason=why, factor=policy.factor, rate=bundle.lr
            )
            report["changes"] += 1
            report["events"] = (report["events"] + [item])[-16:]
            print("[Kohaku LR]", item, flush=True)
        return ok

    def dump():
        return dict(save(), kohaku_feedback=policy.state())

    def restore(state):
        load(state)
        if "kohaku_feedback" in state:
            policy.restore(state["kohaku_feedback"])
            set_rates()

    bundle.step = step
    bundle.state_dict = dump
    bundle.load_state_dict = restore
