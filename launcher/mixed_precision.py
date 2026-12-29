"""Two-pass projection calibration with a byte-constrained allocation.

No tensors or sample identities are persisted. The value function is a local
error proxy, not a predicted training loss or image score.
"""

import hashlib
import itertools
import json
import math
from pathlib import Path

from adaptive import MIB, PARTS, extra_bytes, validate_rows


def original_model(path):
    from safetensors import safe_open

    path = Path(path).resolve()
    stat = path.stat()
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        depth = sum(
            k.endswith(".proj.qkv.weight") and k.startswith("layers.") for k in keys
        )
        if not depth:
            raise ValueError("精度优化需要未量化的 MOSS BF16 单文件。")
        for i in range(depth):
            for part in ("qkv", "o", "ffn_up_gate", "ffn_down"):
                name = f"layers.{i}.proj.{part}.weight"
                if name not in keys or reader.get_slice(name).get_dtype() != "BF16":
                    raise ValueError("精度优化要求每个主层投影均来自原始 BF16 权重。")
    return dict(
        path=str(path), depth=depth, size=stat.st_size, mtime=str(stat.st_mtime_ns)
    )


def verify_model(info):
    path = Path(info["path"])
    st = path.stat()
    if st.st_size != info["size"] or str(st.st_mtime_ns) != info["mtime"]:
        raise ValueError("原始底模在生成方案后被修改，请重新校准。")
    return path


def _prune(options):
    best = -1
    for cost, (gain, names) in sorted(options.items()):
        if gain > best:
            yield cost, (gain, names)
            best = gain


def _include(frontier, choices, capacity, swap_room=False):
    expanded = {}
    for cost, (score, names) in frontier.items():
        for extra, (gain, added) in choices.items():
            total = cost + extra
            if total + (extra if swap_room else 0) > capacity:
                continue
            if total not in expanded or score + gain > expanded[total][0]:
                expanded[total] = score + gain, names + added
    return dict(_prune(expanded))


def choose_v2(data, budget_mib, slots, joint=False):
    depth = data["depth"]
    validate_rows(data["rows"], depth)
    slots = min(int(slots), depth)
    if slots < 2:
        raise ValueError("混合精度 2.0 至少需要两个驻留槽位。")
    keep = depth if slots == depth else slots - 2
    capacity = int(budget_mib) * MIB
    rows, better = [], set()
    groups = [[] for _ in range(depth)]
    for row in sorted(data["rows"], key=lambda r: (r["index"], PARTS.index(r["part"]))):
        name = f"layers.{row['index']}.proj.{row['part']}"
        grad = row["gradient"]
        # Pay for a slower dX only for material, measured improvements.
        if "grad16" in row:
            alt = row["grad16"]
            if not math.isfinite(alt) or alt < 0:
                raise ValueError("16 位反向校准数据无效。")
            if grad - alt >= 1.0 and alt <= 0.75 * grad:
                better.add(name)
                grad = alt
        risk = row["output"] ** 2 + grad**2
        groups[row["index"]].append((row["elements"], risk, name))
        rows.append(dict(row, effectiveGradient=grad, risk=risk))
    zero = {0: (0.0, ())}
    active = zero
    cold = []
    # During a later shrink, a formerly resident block can become the
    # largest block in *both* swap slots. For each prefix reserve one
    # additional copy of its last block. Earlier, shorter prefixes cost
    # no more when that same block is the largest. At full residency a
    # one-slot shrink sends the last three blocks to the two swap slots.
    full_joint = joint and keep == depth and depth > 2
    hot = depth - 3 if full_joint else keep
    for i, group in enumerate(groups):
        levels = zero
        for size, value, name in group:
            levels = _include(levels, {0: (0, ()), size: (value, (name,))}, capacity)
        if i < hot:
            active = _include(active, levels, capacity, swap_room=joint and depth > 2)
        else:
            cold.append(levels)
    # Two interchangeable swap slots must fit the largest streamed block.
    # For each possible capacity all cold blocks can optimize independently.
    if full_joint:
        tails = {}
        for sizes in itertools.product(*cold):
            need = max(sum(sizes), 2 * max(sizes))
            if need > capacity:
                continue
            picks = [level[c] for level, c in zip(cold, sizes)]
            value = sum(p[0] for p in picks)
            if need not in tails or value > tails[need][0]:
                tails[need] = value, sum((p[1] for p in picks), ())
        active = _include(active, dict(_prune(tails)), capacity)
    elif cold:
        tails = {}
        for limit in sorted(set().union(*(d.keys() for d in cold))):
            if 2 * limit > capacity:
                break
            picks = [d[max(c for c in d if c <= limit)] for d in cold]
            tails[2 * limit] = sum(p[0] for p in picks), sum((p[1] for p in picks), ())
        active = _include(active, tails, capacity)
    _, chosen = max(active.values(), key=lambda item: item[0])
    if not chosen and not better:
        raise ValueError("当前预算无法保护任何投影，请增加 BF16 预算。")
    selected = set(chosen)
    usage = [sum(n for n, _, name in group if name in selected) for group in groups]
    cost = extra_bytes(usage, keep)
    grad16 = sorted(better.difference(selected))
    digest = hashlib.sha256(json.dumps([sorted(chosen), grad16]).encode()).hexdigest()[
        :12
    ]
    return dict(
        key=data["key"],
        mask=digest,
        version=2,
        mode=data.get("mode", "int8"),
        compensated=data.get("compensated", False),
        pool=data["pool"],
        steps=data["steps"],
        slots=slots,
        keep=keep,
        budget=int(budget_mib),
        extra=cost / MIB,
        selected=list(chosen),
        grad16=grad16,
        rows=sorted(rows, key=lambda row: -row["risk"]),
    )
