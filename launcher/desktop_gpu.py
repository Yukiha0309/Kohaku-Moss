"""Read-only DiT metadata, weight-stream plans and a single-GPU planning estimate."""

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
# Named defaults from kohakumoss.memory.profiles. Auto is resolved at launch.
DEFAULTS = {"balanced": 16, "low": 4, "minimal": 2}
LAYER = re.compile(
    r"^(?:(?:model\.)?diffusion_model\.|transformer\.)?layers\.(\d+)\.(.+)$"
)


@dataclass(frozen=True)
class Model:
    depth: int
    dim: int
    ffn: int
    stored: str
    name: str


def model_files(weights, choice, variant, full):
    """Match the desktop's ComfyUI selection and the trainer's HF directory order."""
    if not weights:
        return []
    root = ROOT / Path(weights).expanduser()
    if choice:
        file = Path(choice)
        if not file.is_absolute():
            file = root / "diffusion_models" / file
        return [file] if file.is_file() else []
    if root.is_file():
        return [root]
    for base in (root / variant, root / "base", root):
        files = sorted((base / "transformer").glob("*.safetensors"))
        if files:
            return files
    kinds = ("bf16", "int8_convrot") if full else ("int8_convrot", "bf16")
    for kind in kinds:
        file = root / "diffusion_models" / f"moss_image_{variant}_{kind}.safetensors"
        if file.is_file():
            return [file]
    return []


@lru_cache(maxsize=12)
def read_headers(signature):
    # Only the little-endian header length and JSON. No torch, pickle, or weight bytes.
    indices = set()
    dim = ffn = 0
    stored = ""
    for file, size, _ in signature:
        with file.open("rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            if not 2 <= length <= min(size - 8, 32 * 1024**2):
                raise ValueError("bad header size")
            header = json.loads(handle.read(length))
        for key, spec in header.items():
            match = LAYER.match(key)
            if not match:
                continue
            i, part = int(match[1]), match[2]
            if part == "proj.ffn_down.weight":
                indices.add(i)
                if i == 0:
                    dim, ffn = map(int, spec["shape"])
                    stored = spec["dtype"]
    if (
        not indices
        or min(indices) != 0
        or max(indices) != len(indices) - 1
        or min(dim, ffn) < 1
    ):
        raise ValueError("missing or non-contiguous MOSS layers")
    name = (
        signature[0][0].name if len(signature) == 1 else f"HF · {len(signature)} 个分片"
    )
    return Model(len(indices), dim, ffn, stored, name)


def detect(weights, choice, variant, full):
    files = model_files(weights, choice, variant, full)
    if not files:
        return None
    signature = []
    for file in files:
        stat = file.stat()
        signature.append((file, stat.st_size, stat.st_mtime_ns))
    return read_headers(tuple(signature))


def manual(v):
    return v["stream_override"] == "ring" or (
        v["stream_override"] == "balanced_ring" and v["memory"] == "balanced"
    )


def describe(depth, stream, requested):
    """Mirror WeightStream.__init__. Swap retains no frozen blocks."""
    if stream == "off":
        return f"全部常驻 {depth}/{depth} 块（100%）", depth, 0
    if stream not in ("ring", "swap") or requested is None:
        return f"共 {depth} 块 · 启动时自动分配槽位", 0, 0
    slots = min(requested, depth)
    kept = 0 if stream == "swap" else (depth if slots == depth else slots - 2)
    rotating = slots - kept
    text = f"GPU 槽位 {slots}/{depth}（{slots / depth:.1%}） · 固定常驻 {kept} 块 · 轮换 {rotating} 槽"
    return text, kept, rotating


def memory_estimate(model, v, total, caption):
    """Approximation of memory/estimate.py for desktop profiles, without loading torch.

    Budget 80% of physical VRAM. Model training only, not encoder or sampler peaks.
    Use the configured per-step upper bound and the longest estimated caption.
    """
    n, d, f = model.depth, model.dim, model.ffn
    profile = v["memory"]
    if profile == "auto":
        profile = "balanced"  # reference only, never write the plan
    if v["cache"] != "offline":
        return "在线编码的显存开销不确定，暂不推荐槽位。"
    full = v["algorithm"] == "full"
    precision = v["base_precision"]
    if full and precision != "compute":
        return "全量微调需选择 compute 精度。"
    if precision == "auto":
        precision = {
            "I8": "int8",
            "F8_E4M3": "fp8",
            "F8_E4M3FN": "fp8",
            "F16": "compute",
            "BF16": "compute",
            "F32": "compute",
        }.get(model.stored)
    if not precision:
        return "未识别权重精度，暂不推荐槽位。"
    wb = {"compute": 2, "mxfp8": 1 + 1 / 32}.get(precision, 1)
    area = int(v["target_area"]) if v["target_area"] else int(v["resolution"]) ** 2
    img = max(1, area // 256)
    budget = int(v["max_tokens"])
    if area < 256 or budget < 2:
        raise ValueError()
    if v["batching"] == "count":
        batch = int(v["batch_size"])
        if batch < 1:
            raise ValueError()
        tokens = min(img + caption, budget) * batch
        text = min(caption, budget - 1) * batch
    else:
        tokens = budget
        text = math.ceil(tokens * caption / (img + caption))

    # MOSS joint blocks, two text-refiner blocks, projections and modulation.
    block = 4 * d * d + 3 * d * f + 2 * d + 256
    rest = 2 * (block + 5 * d + 2 * f) + 9 * d * d + (4096 + 512 + 13) * d
    light = profile in ("low", "minimal")
    state = {"adamw16": 4, "adamw8bit": 2, "adamw8bit_kernel": 2, "prodigy": 16}.get(
        v["optimizer"], 8
    )
    fixed = 0.25 * GIB + rest * (
        (2 if v["optimizer"] == "adamw16" else 4) if full else wb
    )
    if full:
        # Swap gradients, optimizer staging, largest on-device parameter.
        largest = max(6 * d * d, 4096 * d)
        fixed += block * 2 + 3 * block * (18 if light else 6)
        fixed += 48 * largest if light else (n * block + rest) * state
        if profile == "minimal":
            fixed += 12 * largest
    else:
        rank = int(v["dim"])
        if rank < 1:
            raise ValueError()
        # Fused QKV, output, FFN up/gate and down, plus optional text refiner.
        params = (
            (n + 2 * int(v["train_text_refiner"] == "True")) * rank * (8 * d + 3 * f)
        )
        fixed += params * (
            4 + (0 if profile == "minimal" else 4) + (0 if light else state)
        )
    activation = 12 * d + 3 * f
    saved = (
        n * activation if profile == "speed" else ((2 if light else n) * d + activation)
    )
    fixed += (
        2 * (tokens * (saved + 4 * d) + text * 2 * activation)
        + max(0, tokens - text) * 512
    )
    if precision != "compute":
        fixed += 2 * (block + 4 * f * d)
        if precision in ("fp8_compute", "mxfp8"):
            fixed += tokens * 2 * f
    remaining = (total * 0.80 - 0.88 * GIB) / 1.12 - fixed
    limit = min(n, math.floor(remaining / (block * wb)))
    slots = int(v["stream_resident"]) if manual(v) else DEFAULTS.get(profile, n)
    usage = (fixed + min(n, max(2, slots)) * block * wb) * 1.12 + 0.88 * GIB
    return limit, usage
