"""MOSS INT8 forward. Contiguous N×K weights, register-local two-axis scaling.

The reduction length and weight width are fixed at compile time. Only the
last token tile may be partial. Its invalid rows read row zero and never
write, keeping the reduction loop unpredicated even for irregular sequences.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fw(
    A,
    B,
    RS,
    CS,
    Y,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
    GROUP: tl.constexpr,
):
    idx = tl.program_id(0)
    nm = tl.cdiv(M, TM)
    nn = N // TN
    start = idx // (GROUP * nn) * GROUP
    h = tl.minimum(nm - start, GROUP)
    tile = idx % (GROUP * nn)
    mi = start + (tile % h)
    ni = tile // h
    rows = mi * TM + tl.arange(0, TM)
    valid = tl.where(rows < M, rows, 0)
    cols = ni * TN + tl.arange(0, TN)
    inner = tl.arange(0, TK)
    pa = A + valid[:, None] * K + inner[None, :]
    pb = B + cols[:, None] * K + inner[None, :]
    accum = tl.full((TM, TN), 0, tl.int32)
    for i in range(K // TK):
        x = tl.load(pa + i * TK)
        w = tl.load(pb + i * TK)
        accum = tl.dot(x, tl.trans(w), accum, out_dtype=tl.int32)
    rs = tl.load(RS + valid)
    cs = tl.load(CS + cols)
    y = (accum.to(tl.float32) * rs[:, None]) * cs[None, :]
    tl.store(
        Y + rows[:, None] * N + cols[None, :], y.to(tl.bfloat16), rows[:, None] < M
    )


def product(a, rs, b, cs, cfg):
    m, k = a.shape
    n = b.shape[0]
    tm, tn, tk, w, s, g = cfg
    y = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    _fw[(triton.cdiv(m, tm) * (n // tn),)](
        a, b, rs, cs, y, m, k, n, tm, tn, tk, g, num_warps=w, num_stages=s
    )
    return y


# Reference presets from the MOSS INT8 backend. The dispatch check below
# only substitutes a settled runner that actually matches the comparison.
TILE = (128, 128, 64, 4, 4, 8)
FUSED = dict(impl="fused", bm=128, bn=128, bk=128, warps=8, stages=3)
SHAPES = {(3072, 3072): FUSED, (16384, 3072): FUSED, (3072, 8192): dict(impl="cublas")}


def eligible(x, xs, w, ws, bias, dtype):
    if (
        bias is not None
        or dtype != torch.bfloat16
        or not x.is_cuda
        or x.ndim != 2
        or tuple(w.shape) not in SHAPES
    ):
        return False
    n, k = w.shape
    return (
        1024 <= x.shape[0] <= 16384
        and x.shape[1] == k
        and xs.shape == (x.shape[0],)
        and ws.shape == (n,)
        and x.dtype == w.dtype == torch.int8
        and xs.dtype == ws.dtype == torch.float32
        and all(a.device == x.device and a.is_contiguous() for a in (x, xs, w, ws))
    )


def references(backend, shape, device, max_tokens):
    """Keep the local tuning table read-only. Bucket by the upstream key.

    One measurement per distinct settled configuration, using an irregular
    sequence from one of its buckets. Cold buckets also test the normal
    cuBLAS fallback. The actual runtime binding has the final say.
    """
    n, k = shape
    available = backend.fused_candidates(device, k)
    table = backend.tuner.table("int8_fwd", device)
    groups = {}
    for bucket in (1024, 2048, 4096, 8192, 16384):
        if max_tokens < 1024 or bucket > backend.pow2(max_tokens, 32):
            break
        key = f"m{bucket}_n{n}_k{k}_{torch.bfloat16}_bFalse"
        cfg = table.get(key)
        for choice in [cfg] if cfg is not None else [available[0], SHAPES[shape]]:
            if choice not in available:
                continue
            index = available.index(choice)
            groups.setdefault(index, set()).add(bucket)
    for index, buckets in groups.items():
        representative = min(buckets, key=lambda b: abs(b - 8192))
        rows = min(max_tokens, max(1024, representative // 2 + 9))
        yield available[index], sorted(buckets), rows


def probe(backend, shape, gen, config, rows):
    from backward_engine import compare, faster

    n, k = shape

    def rand(*dims):
        return torch.randint(
            -127, 128, dims, device="cuda", dtype=torch.int8, generator=gen
        )

    a, w = rand(rows, k), rand(n, k)
    xs = torch.rand(rows, device="cuda", generator=gen)
    ws = torch.rand(n, device="cuda", generator=gen)
    ref = backend.gemm_runner(config)

    def baseline():
        return ref(a, xs, w, ws, None, torch.bfloat16)

    def candidate():
        return product(a, xs, w, ws, TILE)

    exact = torch.equal(baseline(), candidate())
    old, new = compare(baseline, candidate, 4)
    return dict(
        shape=list(shape),
        exact=exact,
        rows=rows,
        reference=config["impl"],
        config=config,
        native_ms=old,
        kernel_ms=new,
        enabled=exact and faster(old, new),
        hits=0,
    )


def install(report, max_tokens=16384):
    from kohakumoss_kernels.backends.triton import int8

    gen = torch.Generator(device="cuda").manual_seed(2477)
    saved = int8.gemm_runner
    dev = torch.cuda.current_device()
    choices = {}
    for shape in SHAPES:
        for cfg, buckets, rows in references(
            int8, shape, torch.device("cuda", dev), max_tokens
        ):
            row = probe(int8, shape, gen, cfg, rows)
            row["buckets"] = buckets
            report["checks"].append(row)
            if row["enabled"]:
                choices.setdefault(shape, []).append((cfg, row))
    if not choices:
        if not report["checks"]:
            report["reason"] = "当前 Token 上限或调优配置没有适用的矩阵"
        return

    def factory(cfg):
        native = saved(cfg)
        selected = {
            (shape, b): row
            for shape, configs in choices.items()
            for config, row in configs
            if cfg == config
            for b in row["buckets"]
        }

        def run(x, xs, w, ws, bias, dtype):
            shape = tuple(w.shape)
            if (
                selected
                and x.device.index == dev
                and eligible(x, xs, w, ws, bias, dtype)
            ):
                bucket = int8.pow2(x.shape[0], 32)
                choice = selected.get((shape, bucket))
                key = (
                    "fwd",
                    dev,
                    bucket,
                    shape[0],
                    shape[1],
                    dtype,
                    True,
                )
                # Never take over during the upstream tuner's timing passes.
                if choice is not None and int8._RESOLVED.get(key) is run:
                    result = product(x, xs, w, ws, TILE)
                    choice["hits"] += 1
                    report["hits"] += 1
                    return result
            report["fallback"] += 1
            return native(x, xs, w, ws, bias, dtype)

        return run

    int8.gemm_runner = factory
