"""Real sample calibration and budgeted dense projection selection."""

import hashlib
import json
import math
from pathlib import Path

PARTS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
MIB = 1 << 20


def validate(v):
    if not (
        v["algorithm"] == "lora"
        and v["precision"] == "bf16"
        and v["base_precision"] == "int8"
        and (v["int8_compute"] == "on" or v["protect"] == "adaptive2")
        and v["int8_dgrad"] in ("int8", "16bit")
        and v["cache"] == "offline"
        and v["train_text_refiner"] == "False"
        and v["transformer"]
    ):
        raise ValueError(
            "逐层校准需要明确选择原始 BF16 DiT、BF16 LoRA、INT8 基础精度、离线缓存，并关闭文本精炼层。原版还需开启 INT8 矩阵计算。"
        )
    if not (
        v["slot_plan"] == "auto"
        or (v["slot_plan"] == "joint" and v["protect"] == "adaptive2")
        or v["stream_override"] == "ring"
        or (v["stream_override"] == "balanced_ring" and v["memory"] == "balanced")
    ):
        raise ValueError("逐层校准请选择 ring 流式加载或自动驻留。")
    if not v["bf16_mib"].isdigit() or not 1 <= int(v["bf16_mib"]) <= 65536:
        raise ValueError("额外 BF16 权重预算应为 1 至 65536 MiB。")


def signature(v, file, info):
    def identity(path):
        st = path.stat()
        return str(path.resolve()), st.st_size, st.st_mtime_ns

    fields = (
        "variant dataset txt_as caption caption_variants resolution target_area "
        "batching batch_size max_tokens overlong seed dim alpha rank_plan int8_dgrad "
        "optimizer lr kernel"
    ).split()
    init = v["init_from"].strip()
    payload = [
        1,
        identity(file),
        info["workload"],
        info["images"],
        identity(Path(init) / "trainable.safetensors") if init else "",
        [v[k] for k in fields],
    ]
    if v.get("protect") == "adaptive2" or v.get("residual", "off") != "off":
        payload += ["v2.1", v["protect"], v["int8_compute"], v["residual"], v["refine"]]
    if v.get("loraplus_ratio", "1") != "1":
        payload += ["loraplus", v["loraplus_ratio"]]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:24]


def validate_rows(rows, depth):
    expected = {(i, p) for i in range(depth) for p in PARTS}
    if (
        len(rows) != len(expected)
        or {(r["index"], r["part"]) for r in rows} != expected
    ):
        raise ValueError("校准记录不完整，请重新校准。")
    for r in rows:
        if (
            not all(math.isfinite(r[k]) and r[k] >= 0 for k in ("output", "gradient"))
            or r["elements"] <= 0
            or r["tokens"] <= 0
        ):
            raise ValueError("校准记录异常，请重新校准。")


def choose(data, budget_mib, slots):
    """Reserve actual bytes for kept layers and two maximum-sized swap buffers.

    A BF16 element costs one byte above INT8. Ignoring the removed FP32 scale
    vector slightly overestimates the extra weight storage.
    """
    depth = data["depth"]
    validate_rows(data["rows"], depth)
    slots = min(slots, depth)
    if slots < 2:
        raise ValueError("驻留槽位至少需要 2 个。")
    keep = depth if slots == depth else slots - 2
    capacity = int(budget_mib) * MIB
    used = [0] * depth
    selected = []
    order = sorted(data["rows"], key=lambda r: -max(r["output"], r["gradient"]))
    for row in order:
        idx, n = row["index"], row["elements"]
        if not max(row["output"], row["gradient"]):
            continue
        used[idx] += n
        if extra_bytes(used, keep) > capacity:
            used[idx] -= n
        else:
            selected.append(f"layers.{idx}.proj.{row['part']}")
    if not selected:
        raise ValueError("当前预算无法保护任何投影，请增加 BF16 预算。")
    digest = hashlib.sha256(json.dumps(sorted(selected)).encode()).hexdigest()[:12]
    return dict(
        key=data["key"],
        pool=data["pool"],
        steps=data["steps"],
        mask=digest,
        slots=slots,
        keep=keep,
        budget=int(budget_mib),
        extra=extra_bytes(used, keep) / MIB,
        selected=selected,
        rows=order,
    )


def extra_bytes(usage, keep):
    return sum(usage[:keep]) + 2 * max(usage[keep:], default=0)


def packed_ring(base):
    """Keep upstream copy/event semantics. Allocate each retained block once.

    A conventional ring allocates the union of all dense and quantized keys
    in every slot. For a mixed plan that can exceed even a full BF16 model.
    """
    import torch

    class MixedRing(base):
        def __init__(self, host, layout, device, n_slots, keep, copier, stats):
            super().__init__(host, {}, device, n_slots, keep, copier, stats)
            sizes = [
                sum((t.nbytes + 255) // 256 * 256 for t in block.values())
                for block in host
            ]
            self.block_bytes = sizes
            self.device = torch.device(device)
            tail = max(sizes[keep:], default=0)
            self.buffers = [
                torch.empty(
                    sizes[i] if i < keep else tail, dtype=torch.uint8, device=device
                )
                for i in range(n_slots)
            ]
            self.views = {}

        def storages(self):
            return self.buffers

        def ensure(self, index):
            # The chosen victim can be redirected to a differently sized
            # slot. Wait on the slot we filled, not the original victim.
            if index not in self.slot_of:
                self._load(index, self._victim())
            slot = self.slot_of[index]
            self.active = index
            self.clock += 1
            self.age[slot] = self.clock
            self.copier.wait(slot)

        def _load(self, index, slot):
            if index < self.keep:
                slot = index
            elif slot < self.keep:
                slot = min(
                    (
                        s
                        for s in range(self.keep, self.n_slots)
                        if self.held[s] != self.active or self.held[s] is None
                    ),
                    key=self.age.__getitem__,
                )
            if (slot, index) not in self.views:
                buf = self.buffers[slot]
                block, start = {}, 0
                for key, t in self.host[index].items():
                    block[key] = (
                        buf.narrow(0, start, t.nbytes).view(t.dtype).view(t.shape)
                    )
                    start += (t.nbytes + 255) // 256 * 256
                self.views[slot, index] = block
            self.slots[slot] = self.views[slot, index]
            super()._load(index, slot)

    return MixedRing


def install_ring(plan):
    import importlib

    stream = importlib.import_module("kohakumoss.offload.weights.stream")
    parent = stream.SlotRing
    mixed = packed_ring(parent)
    protected = set(plan["selected"])

    def ring(host, layout, device, n_slots, keep, copier, stats):
        if copier.trainable or not any(k.startswith("proj.") for k in layout):
            return parent(host, layout, device, n_slots, keep, copier, stats)
        actual = {
            f"layers.{i}.proj.{part}"
            for i, block in enumerate(host)
            for part in PARTS
            if "proj." + part in block
        }
        if actual != protected or n_slots != plan["slots"] or keep != plan["keep"]:
            raise RuntimeError("实际驻留槽位或权重精度与校准方案不符，已中止。")
        print(
            f"[Kohaku] verified {len(actual)} BF16 projections across {len(host)} layers, "
            f"{n_slots} slots",
            flush=True,
        )
        return mixed(host, layout, device, n_slots, keep, copier, stats)

    stream.SlotRing = ring
