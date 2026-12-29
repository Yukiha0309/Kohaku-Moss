"""Optional, process-local row packing for the upstream Triton INT8 backend."""

import atexit
import ctypes as ct
import json
import statistics
from pathlib import Path

import torch

THREADS = {3072: 256, 4096: 256, 8192: 512, 16384: 512}


def compile_rows():
    source = Path(__file__).with_name("src") / "quant_rows.cu"
    kernel = torch.cuda._compile_kernel(source.read_text("utf8"), "kohaku_rows")
    # Use a fixed ABI on Win64. The generic torch wrapper boxes each argument
    # separately, which dominates the runtime on small matrices.
    launch = ct.WinDLL("nvcuda.dll").cuLaunchKernel
    ptr, uint = ct.c_void_p, ct.c_uint
    launch.argtypes = [ptr] + [uint] * 7 + [ptr, ptr, ptr]
    launch.restype = ct.c_int
    if ct.sizeof(ptr) != 8 or not kernel.func:
        raise RuntimeError("Win64 CUDA driver required")
    packed = ptr * 6

    def run(x, scale, q, s, m, k):
        # Driver reads 8 bytes for each pointer, 4 for each int. Local argument
        # storage stays alive until launch returns. Use the active PyTorch stream.
        values = packed(
            x.data_ptr(),
            scale.data_ptr() if scale is not None else 0,
            q.data_ptr(),
            s.data_ptr(),
            k,
            int(scale is not None),
        )
        p = ct.addressof(values)
        args = packed(p, p + 8, p + 16, p + 24, p + 32, p + 40)
        status = launch(
            kernel.func,
            m,
            1,
            1,
            THREADS[k],
            1,
            1,
            0,
            torch.cuda.current_stream().cuda_stream,
            args,
            None,
        )
        if status:
            raise RuntimeError(f"cuLaunchKernel failed: {status}")

    return run


def supported(x, scale, group):
    if (
        group
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or not x.is_contiguous()
        or x.shape[1] not in THREADS
        or not 1 <= x.shape[0] < 2**31
        or x.data_ptr() % 8
    ):
        return False
    return scale is None or (
        scale.device == x.device
        and scale.dtype == torch.float32
        and scale.shape == (x.shape[1],)
        and scale.is_contiguous()
        and scale.data_ptr() % 16 == 0
    )


def _pack(kernel, x, scale):
    m, k = x.shape
    q = torch.empty_like(x, dtype=torch.int8)
    s = x.new_empty(m, dtype=torch.float32)
    kernel(x, scale, q, s, m, k)
    return q, s


def compare(native, kernel, k, scaled, rows=4104):
    """Time the same workload with alternating order, no global RNG draws."""
    gen = torch.Generator(device="cuda").manual_seed(119)
    x = torch.randn(rows, k, generator=gen, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[1].mul_(1e-17)
    x[2, :6] = x.new_tensor([127, -127, 0.5, 1.5, -0.5, -1.5])
    sc = torch.rand(k, device="cuda", generator=gen) if scaled else None
    if not supported(x, sc, 0):
        raise RuntimeError("unsupported layout")
    pair = (lambda: native(x, sc, 0), lambda: _pack(kernel, x, sc))
    ref, got = (fn() for fn in pair)
    exact = all(torch.equal(a, b) for a, b in zip(ref, got))
    del ref, got
    times = [[], []]
    for i in range(8):
        for j in (i % 2, 1 - i % 2):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(8):
                pair[j]()
            end.record()
            end.synchronize()
            if i:
                times[j].append(start.elapsed_time(end) / 8)
    old, new = map(statistics.median, times)
    return dict(
        width=k,
        scaled=scaled,
        rows=rows,
        native_ms=old,
        cuda_ms=new,
        exact=exact,
        enabled=exact and new < old * 0.97,
    )


def install(folder):
    dest = Path(folder) / "cuda_rows.json"
    report = dict(checks=[], hits=0, fallback=0)

    def save():
        dest.write_text(json.dumps(report, indent=2), encoding="utf8")

    try:
        from kohakumoss_kernels.backends.triton import int8

        dev = torch.cuda.current_device()
        if torch.cuda.get_device_capability(dev)[0] < 8:
            raise RuntimeError("sm80+ required")
        kernel = compile_rows()
        native = int8.quant_rows
        approved = set()
        for k in THREADS:
            for scaled in (False, True):
                row = compare(native, kernel, k, scaled)
                report["checks"].append(row)
                if row["enabled"]:
                    approved.add((k, scaled))
        torch.cuda.empty_cache()
    except Exception as exc:
        report["reason"] = type(exc).__name__
        print("[Kohaku CUDA] native fallback:", str(exc)[:400], flush=True)
        save()
        return

    def dispatch(x, col_scale, group):
        if (
            supported(x, col_scale, group)
            and x.shape[0] >= 1024
            and x.device.index == dev
            and torch.cuda.current_device() == dev
            and (x.shape[1], col_scale is not None) in approved
        ):
            out = _pack(kernel, x, col_scale)
            report["hits"] += 1
            return out
        report["fallback"] += 1
        return native(x, col_scale, group)

    print("[Kohaku CUDA] verified and faster:", sorted(approved), flush=True)
    save()
    atexit.register(save)
    if approved:
        int8.quant_rows = dispatch
