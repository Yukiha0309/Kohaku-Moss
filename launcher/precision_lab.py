"""Fixed CUDA workload, actual trainer linears, independent FP32 references."""

import json
import math
import statistics
import sys
import time
from pathlib import Path

MODES = ["compute", "int8", "int8/16bit", "int8/int8", "fp8", "fp8_compute"]


def mode(v):
    name = v["base_precision"]
    if name == "int8" and v["int8_compute"] == "on":
        name += "/" + v["int8_dgrad"]
    return name


def run(report=lambda msg: None, stop=lambda: None):
    import torch

    from kohakumoss.quant.compute import ComputeWeight
    from kohakumoss.quant.weights import QuantWeight
    from kohakumoss_kernels import registry
    from kohakumoss_kernels.tuning import tuner

    tuner.set_mode("off")
    registry.load_backends()
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = torch.cuda.get_device_properties(0)
    bf = torch.bfloat16
    if gpu.major < 8:
        raise ValueError(
            "训练内核精度测试需要支持 BF16 的 NVIDIA 显卡，请使用显卡快测。"
        )
    # CPU generator supplies identical activation, weight and target bits.
    gen = torch.Generator().manual_seed(2103)

    def make():
        return (
            torch.randn(1024, 1024, generator=gen, dtype=torch.float32)
            .bfloat16()
            .cuda()
        )

    x = make()
    w = make() / 32
    target = make().float()
    base = x.float() @ w.float().T
    loss = (base - target).square().mean()
    g = 2 * (base - target) / base.numel()
    dx = g @ w.float()

    def rel(a, b):
        value = float((a.float() - b).norm() / b.norm().clamp_min(1e-18)) * 100
        if not math.isfinite(value):
            raise ValueError("非有限值")
        return value

    rows = []
    for key in MODES:
        stop()
        report("校验前向、输入梯度和损失 · " + key)
        try:
            if key.startswith("fp8") and (gpu.major, gpu.minor) < (8, 9):
                raise ValueError("此设备未启用 FP8")
            if key == "compute":

                def linear(t):
                    return t @ w.T
            else:
                if key == "fp8_compute":
                    layer = ComputeWeight.from_weight(w, "row", dgrad=False)
                else:
                    layer = QuantWeight.from_weight(w, key.split("/")[0])
                    if "/" in key:
                        layer.int8_dgrad = key.split("/")[1]
                layer.bind(bf)

                def linear(t):
                    return layer.linear(t, None)

            def step():
                xx = x.detach().requires_grad_()
                y = linear(xx)
                mse = (y.float() - target).square().mean()
                grad = torch.autograd.grad(mse, xx)[0]
                return y.detach(), grad, mse.detach()

            for _ in range(3):
                y, grad, mse = step()
            times = []
            for _ in range(7):
                stop()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(15):
                    step()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b) / 15)
            rows.append(
                dict(
                    label=key,
                    ok=True,
                    output=rel(y, base),
                    gradient=rel(grad, dx),
                    loss=rel(mse, loss),
                    ms=statistics.median(times),
                )
            )
        except (RuntimeError, ValueError, KeyError, NotImplementedError) as e:
            rows.append(dict(label=key, ok=False, reason="不支持或运行失败"))
            print(
                "[" + key + "]",
                type(e).__name__,
                str(e)[:320],
                file=sys.stderr,
                flush=True,
            )
            torch.cuda.empty_cache()
    if not rows[0]["ok"]:
        raise RuntimeError("BF16 基准失败，请检查训练环境。")
    return dict(
        type="precision",
        protocol="KM-LINEAR-1",
        version="2.1.0",
        gpu=gpu.name,
        capacity=gpu.total_memory / 2**30,
        torch=str(torch.__version__),
        date=int(time.time() * 1000),
        warmup=3,
        iterations=7,
        repeats=15,
        shape=[1024] * 3,
        seed=2103,
        results=rows,
        units=dict(
            ms="ms", output="relative L2 %", gradient="relative L2 %", loss="relative %"
        ),
    )


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(
        json.dumps(run(), ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
