"""BF16 LoRA expansion, residual, SiTU-GLU and gradient projections."""

import torch
import triton
import triton.language as tl

from kohakumoss_kernels.backends.triton.blocks.ffn import situ, situ_grad


@triton.jit
def _expand(
    h,
    U,
    Base,
    offset,
    column,
    r,
    valid,
    R: tl.constexpr,
    N: tl.constexpr,
    GAIN,
    WIDE: tl.constexpr,
):
    u = tl.load(
        U + column[:, None] * R + r[None, :],
        (column < N)[:, None] & (r < R)[None, :],
        0,
    )
    product = tl.dot(h, tl.trans(u), out_dtype=tl.float32)
    b = tl.load(Base + offset, valid, 0)
    if WIDE:
        return (b.to(tl.float32) + product * GAIN).to(tl.bfloat16)
    else:
        delta = product.to(tl.bfloat16)
        delta = (delta.to(tl.float32) * GAIN).to(tl.bfloat16)
        return (b.to(tl.float32) + delta.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _fuse(
    H,
    Up,
    Base,
    Out,
    Grad,
    rows,
    R: tl.constexpr,
    N: tl.constexpr,
    GAIN,
    MLP: tl.constexpr,
    BWD: tl.constexpr,
    WIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BR: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    r = tl.arange(0, BR)
    h = tl.load(
        H + m[:, None] * R + r[None, :], (m < rows)[:, None] & (r < R)[None, :], 0
    )
    width: tl.constexpr = N // 2 if MLP else N
    valid = (m < rows)[:, None] & (n < width)[None, :]
    src = m[:, None] * N + n[None, :]
    first = _expand(h, Up, Base, src, n, r, valid, R, N, GAIN, WIDE)
    if MLP:
        second = _expand(
            h, Up, Base, src + width, n + width, r, valid, R, N, GAIN, WIDE
        )
        a = first.to(tl.float32)
        g = second.to(tl.float32)
        pos = m[:, None] * width + n[None, :]
        if BWD:
            dy = tl.load(Grad + pos, valid, 0).to(tl.float32)
            du, dg = situ_grad(a, g, dy)
            tl.store(Out + src, du.to(tl.bfloat16), valid)
            tl.store(Out + src + width, dg.to(tl.bfloat16), valid)
        else:
            tl.store(Out + pos, situ(a, g).to(tl.bfloat16), valid)
    else:
        tl.store(Out + src, first, valid)


def expansion(h, u, base, gain, mlp, config, grad=None):
    m, n = base.shape
    rank = u.shape[1]
    width = n // 2 if mlp else n
    out = base.new_empty((m, width if grad is None else n))
    bm, bn, warps = config[:3]
    _fuse[(triton.cdiv(m, bm), triton.cdiv(width, bn))](
        h,
        u,
        base,
        out,
        h if grad is None else grad.contiguous(),
        m,
        rank,
        n,
        gain,
        mlp,
        grad is not None,
        len(config) > 3 and config[3],
        bm,
        bn,
        max(16, triton.next_power_of_2(rank)),
        num_warps=warps,
    )
    return out


@triton.jit
def _project(
    A,
    W,
    Out,
    rows,
    K: tl.constexpr,
    R: tl.constexpr,
    TRANS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
):
    # One accumulator per token/rank tile, no split-K rounding.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    r = tl.arange(0, BR)
    value = tl.zeros((BM, BR), tl.float32)
    for i in range(0, K, BK):
        k = i + tl.arange(0, BK)
        a = tl.load(
            A + m[:, None] * K + k[None, :], (m < rows)[:, None] & (k < K)[None, :], 0
        )
        if TRANS:
            pos = k[:, None] + r[None, :] * K
        else:
            pos = k[:, None] * R + r[None, :]
        w = tl.load(W + pos, (k < K)[:, None] & (r < R)[None, :], 0)
        value = tl.dot(a, w, value)
    tl.store(
        Out + m[:, None] * R + r[None, :],
        value.to(tl.bfloat16),
        (m < rows)[:, None] & (r < R)[None, :],
    )


def project(x, w, transposed=False):
    m, k = x.shape
    rank = w.shape[0] if transposed else w.shape[1]
    y = x.new_empty((m, rank))
    _project[(triton.cdiv(m, 32),)](
        x.contiguous(),
        w,
        y,
        m,
        k,
        rank,
        transposed,
        32,
        64,
        max(16, triton.next_power_of_2(rank)),
        num_warps=2,
    )
    return y


class _Add(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, d, u, base, gain, mlp, config):
        h = torch.nn.functional.linear(x, d)
        ctx.save_for_backward(x, d, u, h, base if mlp else None)
        ctx.gain, ctx.mlp, ctx.config = gain, mlp, config
        return expansion(h, u, base, gain, mlp, config)

    @staticmethod
    def backward(ctx, dy):
        x, d, u, h, base = ctx.saved_tensors
        if ctx.mlp:
            dy = expansion(h, u, base, ctx.gain, True, ctx.config, dy)
        dy = dy.contiguous()
        g = dy if ctx.config[3] or ctx.gain == 1.0 else dy * ctx.gain
        q = project(g, u) if ctx.config[4] else g @ u
        if ctx.config[5]:
            h = project(x, d, True)
        dx = q @ d if ctx.needs_input_grad[0] else None
        dd = q.T @ x if ctx.needs_input_grad[1] else None
        du = g.T @ h if ctx.needs_input_grad[2] else None
        if ctx.config[3] and ctx.gain != 1.0:
            dx, dd, du = (v * ctx.gain if v is not None else None for v in (dx, dd, du))
        return dx, dd, du, dy if ctx.needs_input_grad[3] else None, None, None, None


def apply(x, d, u, base, gain, mlp, config):
    return _Add.apply(x, d, u, base, gain, mlp, config)
