"""Triton/CUDA input gradient for unrotated INT8 linears.

Consume the original row-major weight tile directly, keep the integer partial
sum in registers and write a scaled BF16 tile. No transposed weight copy,
global int32 scratch, separate scale pass, or padding of the token sequence.
"""

import torch
import triton
import triton.language as tl

# MOSS Q/K/V/O, FFN down, FFN up+gate. Values specify token/channel tiles,
# reduction depth, warps, pipeline stages and L2 group height.
CONFIGS = {
    (3072, 3072): (128, 64, 128, 4, 3, 8),
    (3072, 8192): (64, 128, 128, 4, 3, 8),
    (16384, 3072): (128, 128, 128, 8, 3, 8),
}


def eligible(dy, w, s, group, mode):
    return (
        not group
        and mode == "int8"
        and dy.is_cuda
        and dy.device == w.device == s.device
        and dy.dtype == torch.bfloat16
        and w.dtype == torch.int8
        and s.dtype == torch.float32
        and tuple(w.shape) in CONFIGS
        and dy.ndim == 2
        and dy.shape[1] == w.shape[0]
        and 1024 <= dy.shape[0] <= 16384
        and s.shape == (w.shape[0],)
        and dy.is_contiguous()
        and w.is_contiguous()
        and s.is_contiguous()
    )


@triton.jit
def _km_dx(
    G,
    W,
    S,
    DX,
    rows,
    K: tl.constexpr,
    N: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
    GROUP: tl.constexpr,
):
    # G [tokens, output channels] times W [output channels, input channels].
    # Schedule strips of token tiles to reuse the same weight tile in L2.
    tid = tl.program_id(0)
    nm = tl.cdiv(rows, TM)
    nn = N // TN
    first = tid // (GROUP * nn) * GROUP
    height = tl.minimum(nm - first, GROUP)
    pos = tid % (GROUP * nn)
    iy = first + pos % height
    ix = pos // height
    m = iy * TM + tl.arange(0, TM)
    n = ix * TN + tl.arange(0, TN)
    k = tl.arange(0, TK)
    # Replicate a valid row in the tail tile; only store real rows.
    src = tl.where(m < rows, m, 0)
    g = G + src[:, None] * K + k[None, :]
    w = W + k[:, None] * N + n[None, :]
    partial = tl.full((TM, TN), 0, tl.int32)
    for i in range(K // TK):
        a = tl.load(g + i * TK)
        b = tl.load(w + i * TK * N)
        partial = tl.dot(a, b, partial, out_dtype=tl.int32)
    scale = tl.load(S + src)
    dx = partial.to(tl.float32) * scale[:, None]
    tl.store(
        DX + m[:, None] * N + n[None, :], dx.to(tl.bfloat16), mask=m[:, None] < rows
    )


def product(g, w, scales, config):
    rows, k = g.shape
    n = w.shape[1]
    tm, tn, tk, warps, stages, group = config
    assert k == w.shape[0] and k % tk == n % tn == 0 and rows > 0
    result = torch.empty((rows, n), dtype=torch.bfloat16, device=g.device)
    _km_dx[(triton.cdiv(rows, tm) * (n // tn),)](
        g,
        w,
        scales,
        result,
        rows,
        k,
        n,
        tm,
        tn,
        tk,
        group,
        num_warps=warps,
        num_stages=stages,
    )
    return result
