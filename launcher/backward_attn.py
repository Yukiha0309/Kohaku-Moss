"""BF16 Triton/CUDA backward for packed MOSS attention (128 channels).

Use head-major FP32 dQ scratch so all the key tiles processing one head
accumulate into consecutive cache lines. Never form the full score matrix.
Offsets fit in int32 under the dispatcher's sequence and stride bounds.
"""

import math

import torch
import triton
import triton.language as tl

CONFIG = (64, 64, 8, 2, 1)


def eligible(a):
    q, k, v, do, m, lg, delta, cu, longest, scale, out = a
    if not q.is_cuda or q.ndim != 3 or q.shape[1:] != (24, 128):
        return False
    n, h, _ = q.shape
    if not (
        1024 <= longest <= n <= 16384
        and 2 <= cu.numel() <= 17
        and cu.ndim == 1
        and cu.dtype in (torch.int32, torch.int64)
        and math.isfinite(scale)
        and scale > 0
    ):
        return False
    return (
        all(t.device == q.device and t.is_contiguous() for t in (*a[:8], out))
        and all(
            t.shape == q.shape and t.dtype == torch.bfloat16 for t in (q, k, v, do, out)
        )
        and all(t.dtype == torch.float32 and t.shape == (h, n) for t in (m, lg, delta))
        and not torch.are_deterministic_algorithms_enabled()
    )


@triton.jit
def _km_prepare(Out, Grad, Delta, Acc, total, H: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    h = pid % H
    row = pid // H * B + tl.arange(0, B)
    d = tl.arange(0, 128)
    idx = (row[:, None] * H + h) * 128 + d[None, :]
    live = row < total
    y = tl.load(Out + idx, live[:, None], 0).to(tl.float32)
    dy = tl.load(Grad + idx, live[:, None], 0).to(tl.float32)
    j = h * total + row
    tl.store(Delta + j, tl.sum(y * dy, axis=1), live)
    tl.store(Acc + j[:, None] * 128 + d[None, :], 0.0, live[:, None])


@triton.jit
def _km_attn(
    Q,
    K,
    V,
    Grad,
    Max,
    Log,
    Delta,
    Acc,
    DK,
    DV,
    Bounds,
    total,
    scale,
    logscale,
    H: tl.constexpr,
    QM: tl.constexpr,
    KN: tl.constexpr,
    HEADS: tl.constexpr,
):
    base = tl.load(Bounds + tl.program_id(2)).to(tl.int32)
    length = tl.load(Bounds + tl.program_id(2) + 1).to(tl.int32) - base
    # Interleave a small number of heads to spread atomic traffic across L2.
    pid = tl.program_id(0)
    head = tl.program_id(1) * HEADS + pid % HEADS
    tile = pid // HEADS
    if tile * KN >= length:
        return
    d = tl.arange(0, 128)
    col = tile * KN + tl.arange(0, KN)
    live = col < length
    loc = ((base + col[:, None]) * H + head) * 128 + d[None, :]
    keys = tl.load(K + loc, live[:, None], 0.0)
    vals = tl.load(V + loc, live[:, None], 0.0)
    dk = tl.full((KN, 128), 0.0, tl.float32)
    dv = tl.full((KN, 128), 0.0, tl.float32)
    # Move boundary predicates out of the hot loop. Each block owns one
    # output K/V stripe; only the final query fragment needs predication.
    end = length // QM * QM
    for offset in range(0, end, QM):
        token = base + offset + tl.arange(0, QM)
        r = (token[:, None] * H + head) * 128 + d[None, :]
        j = head * total + token
        query = tl.load(Q + r)
        grad = tl.load(Grad + r)
        peak = tl.load(Max + j)
        logden = tl.load(Log + j)
        delta = tl.load(Delta + j)
        score = tl.dot(keys, tl.trans(query))
        prob = tl.exp2((score - peak[None, :]) * logscale - logden[None, :])
        prob = tl.where(live[:, None], prob, 0.0)
        dv = tl.dot(prob.to(tl.bfloat16), grad, dv)
        dp = tl.dot(vals, tl.trans(grad))
        ds = (prob * (dp - delta[None, :])).to(tl.bfloat16)
        dk = tl.dot(ds, query, dk)
        dq = tl.dot(tl.trans(ds), keys)
        tl.atomic_add(Acc + j[:, None] * 128 + d[None, :], dq, sem="relaxed")
    if end < length:
        m = end + tl.arange(0, QM)
        # Clamp trailing queries to a valid address, then suppress their
        # probabilities. No out-of-segment reads even for adjacent packed images.
        token = base + tl.minimum(m, length - 1)
        r = (token[:, None] * H + head) * 128 + d[None, :]
        j = head * total + token
        query = tl.load(Q + r)
        grad = tl.load(Grad + r)
        peak = tl.load(Max + j)
        logden = tl.load(Log + j)
        delta = tl.load(Delta + j)
        score = tl.dot(keys, tl.trans(query))
        dp = tl.dot(vals, tl.trans(grad))
        prob = tl.exp2((score - peak[None, :]) * logscale - logden[None, :])
        prob = tl.where((m[None, :] < length) & live[:, None], prob, 0.0)
        ds = (prob * (dp - delta[None, :])).to(tl.bfloat16)
        dv = tl.dot(prob.to(tl.bfloat16), grad, dv)
        dk = tl.dot(ds, query, dk)
        dq = tl.dot(tl.trans(ds), keys)
        tl.atomic_add(
            Acc + j[:, None] * 128 + d[None, :],
            dq,
            mask=m[:, None] < length,
            sem="relaxed",
        )
    tl.store(DK + loc, (dk * scale).to(tl.bfloat16), live[:, None])
    tl.store(DV + loc, dv.to(tl.bfloat16), live[:, None])


@triton.jit
def _km_finish(Acc, DQ, total, scale, H: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    head = pid % H
    token = pid // H * B + tl.arange(0, B)
    d = tl.arange(0, 128)
    dx = tl.load(
        Acc + (head * total + token[:, None]) * 128 + d[None, :],
        token[:, None] < total,
        0.0,
    )
    dest = (token[:, None] * H + head) * 128 + d[None, :]
    tl.store(DQ + dest, (dx * scale).to(tl.bfloat16), token[:, None] < total)


def run(a, dq, dk, dv, config):
    q, k, v, do, m, lg, delta, cu, longest, scale, o = a
    n, h, d = q.shape
    qm, kn, warps, stages, heads = config
    acc = torch.empty((h, n, d), dtype=torch.float32, device=q.device)
    _km_prepare[(triton.cdiv(n, 16) * h,)](o, do, delta, acc, n, h, 16)
    _km_attn[(triton.cdiv(longest, kn) * heads, h // heads, cu.numel() - 1)](
        q,
        k,
        v,
        do,
        m,
        lg,
        delta,
        acc,
        dk,
        dv,
        cu,
        n,
        float(scale),
        scale * math.log2(math.e),
        h,
        qm,
        kn,
        heads,
        num_warps=warps,
        num_stages=stages,
    )
    _km_finish[(triton.cdiv(n, 8) * h,)](acc, dq, n, float(scale), h, 8)
