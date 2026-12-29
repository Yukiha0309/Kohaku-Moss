"""One CTA per output row. Keep candidate residuals in registers."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _codes(x, s):
    return tl.maximum(-127.0, tl.minimum(127.0, libdevice.rint(tl.div_rn(x, s))))


@triton.jit
def _errors(x, y):
    diff = x - y
    rounded = x - y.to(tl.bfloat16).to(tl.float32)
    return tl.sum(diff * diff, 0), tl.sum(rounded * rounded, 0)


@triton.jit
def _fit(W, Q, S, Codes, Scales, Errors, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, B)
    offsets = row * K + cols
    x = tl.load(W + offsets, cols < K, 0).to(tl.float32)
    scale = tl.load(S + row)
    best = tl.load(Q + offsets, cols < K, 0).to(tl.float32)
    old, bf = _errors(x, best * scale)
    score = old
    best_s = scale
    for i in tl.static_range(5):
        ratios = (1.0, 0.985, 0.95, 0.88, 1.015)
        s = scale * ratios[i]
        a = _codes(x, s)
        delta = tl.sum((x - a * s) * a, 0)
        trial = s + tl.div_rn(delta, tl.maximum(1.0, tl.sum(a * a, 0)))
        values = _codes(x, trial)
        candidate, rounded = _errors(x, values * trial)
        take = (candidate < score) & (rounded <= bf) & (trial > 0.0)
        best = tl.where(take, values, best)
        best_s = tl.where(take, trial, best_s)
        score = tl.where(take, candidate, score)
        bf = tl.where(take, rounded, bf)
    tl.store(Codes + offsets, best.to(tl.int8), cols < K)
    tl.store(Scales + row, best_s)
    tl.store(Errors + row * 3, old)
    tl.store(Errors + row * 3 + 1, score)
    tl.store(Errors + row * 3 + 2, (score < old).to(tl.float32))


def fit(w, q, s):
    rows, k = w.shape
    codes = torch.empty_like(q)
    scales = torch.empty_like(s)
    errors = torch.empty((rows, 3), device=w.device, dtype=torch.float32)
    _fit[(rows,)](
        w,
        q,
        s,
        codes,
        scales,
        errors,
        k,
        triton.next_power_of_2(k),
        num_warps=8 if k > 4096 else 4,
        enable_fp_fusion=False,
    )
    return codes, scales, errors.sum(0)
