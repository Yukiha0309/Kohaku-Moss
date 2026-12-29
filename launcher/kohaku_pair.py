"""Experimental Adam-style updates in paired LoRA coordinates.

A is [r, in], B is [out, r]. The deployed weight is proportional to B @ A.
The two directions below are computed together, without ever forming [out, in].
This module is importable by the trainer's dotted-path optimizer factory.
"""

from __future__ import annotations

from collections import defaultdict
import math
import torch

DOWN = ".lora_down.weight"
UP = ".lora_up.weight"
MAX_ELEMENTS = 4 * 1024**2  # Per temporary packed factor batch, not per adapter.
VERSION = 1


def factors(a, b, u, v, balance=0.5, projection=1.0):
    """Return per-rank scale and amount of cancelling motion to subtract.

    Inputs are batches of LoRA pairs and their bias-corrected Adam directions.
    d_j = v_j a_j + b_j u_j, with a, u rows and b, v columns. Its squared
    Frobenius norm divided by (in * out) costs only six vector reductions.
    Scale outliers towards the layer RMS, preserving sum_j ||d_j||^2. This is
    not the squared norm of the sum (different rank terms need not be orthogonal).
    """
    aa = a.square().mean(-1)
    bb = b.square().mean(-2)
    uu = u.square().mean(-1)
    vv = v.square().mean(-2)
    au = (a * u).mean(-1)
    bv = (b * v).mean(-2)
    power = (aa * vv + bb * uu + 2.0 * au * bv).clamp_min_(0)
    # Smoothing protects new/zero ranks. Bounded relative scales also bound
    # their final common renormalization, even if one term dominates.
    avg = power.mean(-1, keepdim=True)
    relative = (power + 1e-30) / (avg + 1e-30)
    scale = relative.pow(-0.5 * balance).clamp_(0.90, 1.10)
    after = (power * scale.square()).mean(-1, keepdim=True)
    scale = scale * ((avg + 1e-30) / (after + 1e-30)).sqrt()
    # Project off (a, -b) in the mean-square metric. This direction changes
    # factor sizes but has zero first-order effect on the LoRA product.
    cancel = projection * (au - bv) / (aa + bb).clamp_min_(1e-30)
    return scale, cancel


def directions(a, b, u, v, balance=0.5, projection=1.0):
    """Out-of-place reference, also used by the packed tensor update path."""
    scale, cancel = factors(a, b, u, v, balance, projection)
    return (
        (u - a * cancel.unsqueeze(-1)) * scale.unsqueeze(-1),
        (v + b * cancel.unsqueeze(-2)) * scale.unsqueeze(-2),
    )


def _pairs(group):
    ps, names = group["params"], group.get("names", ())
    if len(names) != len(ps) or not names or len(set(names)) != len(names):
        raise ValueError("Kohaku Pair 需要完整且不重复的 LoRA 参数名称。")
    keyed = dict(zip(names, ps))
    pairs = []
    for name, a in keyed.items():
        if not name.endswith(DOWN):
            continue
        b = keyed.get(name.removesuffix(DOWN) + UP)
        if b is None or a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(f"LoRA 矩阵配对或形状错误 · {name}")
        if (
            any(p.dtype != torch.float32 or p.numel() == 0 for p in (a, b))
            or a.device != b.device
        ):
            raise ValueError("Kohaku Pair 需要同一设备上的非空 FP32 LoRA 参数。")
        pairs.append((a, b))
    if len(pairs) * 2 != len(ps) or len({id(p) for p in ps}) != len(ps):
        raise ValueError(
            "Kohaku Pair 仅支持成对的标准 LoRA 权重，请关闭 LoRA+、DoRA 和额外可训练项。"
        )
    return pairs


class KohakuPair(torch.optim.Optimizer):
    """One FP32 first and second moment per parameter, no model/teacher copy."""

    def __init__(
        self,
        groups,
        lr=1e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        balance=0.5,
        projection=1.0,
    ):
        if len(betas) != 2 or not all(0 <= b < 1 for b in betas):
            raise ValueError("Adam moment coefficients must be in [0,1)")
        if not (0 <= balance <= 1 and 0 <= projection <= 1):
            raise ValueError("Pair strengths must be in [0,1]")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        super().__init__(
            groups,
            dict(
                lr=lr,
                betas=tuple(betas),
                eps=eps,
                weight_decay=weight_decay,
                balance=balance,
                projection=projection,
                pair_version=VERSION,
            ),
        )
        self._rebind()

    def _rebind(self):
        self._tables = []
        for g in self.param_groups:
            if any(not math.isfinite(g[k]) or g[k] < 0 for k in ("lr", "weight_decay")):
                raise ValueError("lr and weight_decay must be nonnegative and finite")
            self._tables.append(_pairs(g))

    def load_state_dict(self, state_dict):
        groups = state_dict["param_groups"]
        if len(groups) != len(self.param_groups) or any(
            old.get("pair_version") != VERSION or old.get("names") != new["names"]
            for old, new in zip(groups, self.param_groups)
        ):
            raise ValueError("Kohaku Pair 检查点的优化器版本或 LoRA 参数顺序不匹配。")
        super().load_state_dict(state_dict)
        self._rebind()

    def _chunks(self):
        # Validate every pair before changing any parameter. Layers skipped by
        # the trainer keep their own step counter and do not undergo decay.
        batches = []
        for g, pairs in zip(self.param_groups, self._tables):
            buckets = defaultdict(list)
            for a, b in pairs:
                if a.grad is None and b.grad is None:
                    continue
                if (
                    a.grad is None
                    or b.grad is None
                    or a.grad.is_sparse
                    or b.grad.is_sparse
                ):
                    raise ValueError("Kohaku Pair 收到不完整或稀疏的 LoRA 梯度。")
                t = self.state.get(a, {}).get("step", 0)
                if t != self.state.get(b, {}).get("step", 0):
                    raise ValueError("LoRA 参数对的步数不一致。")
                buckets[(a.device, a.shape, b.shape, t)].append((a, b))
            for (_, _, _, step), bucket in buckets.items():
                a, b = bucket[0]
                n = max(1, MAX_ELEMENTS // max(a.numel(), b.numel()))
                for i in range(0, len(bucket), n):
                    batches.append((g, step + 1, bucket[i : i + n]))
        return batches

    def _moment_direction(self, ps, group, step):
        b1, b2 = group["betas"]
        first, second, grads = [], [], []
        for p in ps:
            state = self.state[p]
            if not state:
                state.update(
                    exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p)
                )
            state["step"] = step
            first.append(state["exp_avg"])
            second.append(state["exp_avg_sq"])
            grads.append(p.grad)
        torch._foreach_lerp_(first, grads, 1 - b1)
        torch._foreach_mul_(second, b2)
        torch._foreach_addcmul_(second, grads, grads, value=1 - b2)
        den = (
            torch.stack(second).sqrt_().div_(math.sqrt(1 - b2**step)).add_(group["eps"])
        )
        return torch.stack(first).div_(1 - b1**step).div_(den)

    @torch.no_grad()
    def _update(self, g, step, batch):
        downs, ups = map(list, zip(*batch))
        u = self._moment_direction(downs, g, step)
        v = self._moment_direction(ups, g, step)
        a, b = torch.stack(downs), torch.stack(ups)
        u, v = directions(a, b, u, v, g["balance"], g["projection"])
        decay = 1.0 - g["lr"] * g["weight_decay"]
        a.mul_(decay).add_(u, alpha=-g["lr"])
        b.mul_(decay).add_(v, alpha=-g["lr"])
        torch._foreach_copy_(downs, a.unbind())
        torch._foreach_copy_(ups, b.unbind())

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g, step, batch in self._chunks():
            self._update(g, step, batch)
        return loss


def build(groups, device, lr, betas, eps, balance=0.5, projection=1.0, **kwargs):
    """MOSS optimizer factory. Reject unsupported options before training."""
    if kwargs:
        raise ValueError(f"Unsupported Kohaku Pair options: {sorted(kwargs)}")
    prepared = [
        {k: g[k] for k in ("params", "names", "lr", "weight_decay") if k in g}
        for g in groups
    ]
    optimizer = KohakuPair(
        prepared, lr=lr, betas=betas, eps=eps, balance=balance, projection=projection
    )
    count = sum(len(pairs) for pairs in optimizer._tables)
    print(
        f"[Kohaku Pair] {count} pairs on {device}, balance={balance}, projection={projection}",
        flush=True,
    )
    return optimizer
