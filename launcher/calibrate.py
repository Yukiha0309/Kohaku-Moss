"""Short-lived training process. Pair projection inputs with their actual dL/dy.

Recompute only sampled rows with dense and INT8 bases at identical x and dy.
Neither samples nor gradients are serialized. No instrumentation in real jobs.
"""

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import torch
from adaptive import PARTS
from safetensors import safe_open


def capture(samples):
    from kohakumoss.adapters.build.network import Deferred

    restore = Deferred.restore

    def observe(key, inputs, y):
        if not y.requires_grad or len(samples[key]) >= 2:
            return
        x = inputs[0].detach().flatten(0, -2)
        stride = max(1, len(x) // 32)
        start = (len(x) - min(len(x), 32) * stride) // 2
        selection = slice(start, start + 32 * stride, stride)
        rows = x[selection].clone()

        def record(g):
            # A checkpointed forward can be repeated. Only count backward calls.
            if len(samples[key]) < 2:
                dy = g.detach().flatten(0, -2)[selection].clone()
                samples[key].append((rows, dy))

        y.register_hook(record)

    def attach(self, lyco, linear):
        restore(self, lyco, linear)
        match = re.search(r"layers_(\d+)_proj_(\w+)$", lyco.lora_name)
        if match and match[2] in PARTS:
            key = (int(match[1]), match[2])
            linear.register_forward_hook(lambda m, args, y: observe(key, args, y))

    Deferred.restore = attach


def weight(model, i, part, device="cuda"):
    prefix = f"layers.{i}.proj."
    if part in ("q", "k", "v"):
        w = model.get_slice(prefix + "qkv.weight")
        n = w.get_shape()[0] // 3
        j = "qkv".index(part)
        t = w[j * n : (j + 1) * n, :]
    else:
        t = model.get_tensor(prefix + part + ".weight")
    if t.dtype != torch.bfloat16:
        raise ValueError("校准要求原始 BF16 权重。")
    return t.to(device)


@torch.no_grad()
def replay(w, pairs, mode, compensation=None, compare=False):
    from kohakumoss.quant.weights import quantize
    from kohakumoss_kernels.int8.op import dgrad_reference, fwd_reference

    x, dy = [torch.cat(items).to(torch.bfloat16) for items in zip(*pairs)]
    q, s = quantize(w, "int8")
    if compensation is not None:
        q, s = compensation.fit(w, q, s)
    y, dx = x @ w.T, dy @ w
    if mode == "weight":
        from kohakumoss.quant.weights import dequantize

        dense = dequantize(q, s, x.dtype)
        yq, dxq = x @ dense.T, dy @ dense
    else:
        yq = fwd_reference(x, q, s, None, 0)
        dxq = dgrad_reference(dy, q, s, 0, mode)

    def relative(value, ref):
        err = float(
            (value.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
        )
        if not math.isfinite(err):
            raise ValueError("校准遇到非有限值，请检查精度和训练参数。")
        return 100 * err

    result = dict(
        output=relative(yq, y),
        gradient=relative(dxq, dx),
        elements=w.numel(),
        tokens=len(x),
    )
    if compare and mode == "int8":
        result["grad16"] = relative(dgrad_reference(dy, q, s, 0, "16bit"), dx)
    return result


def run(directory):
    from kohakuengine.cli import main

    directory = Path(directory)
    settings = json.loads((directory / "probe_input.json").read_text("utf8"))
    samples = defaultdict(list)
    capture(samples)
    try:
        main()
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
    torch.cuda.empty_cache()
    rows = []
    comp = None
    if settings.get("compensate"):
        from quant_residual import Compensation

        comp = Compensation({})
    with safe_open(settings["model"], framework="pt", device="cpu") as model:
        for i in range(settings["depth"]):
            for part in PARTS:
                pairs = samples.pop((i, part), [])
                if len(pairs) != 2:
                    raise RuntimeError(
                        f"第 {i} 层 {part} 未采集到两组真实梯度，校准已取消。"
                    )
                stats = replay(
                    weight(model, i, part),
                    pairs,
                    settings["mode"],
                    comp,
                    settings.get("compare", False),
                )
                rows.append(dict(index=i, part=part, **stats))
            if i % 8 == 0:
                print("[Kohaku] replay", i + 1, "/", settings["depth"], flush=True)
    if comp is not None:
        comp.finish()
    (directory / "observed.json").write_text(json.dumps(rows, allow_nan=False), "utf8")
