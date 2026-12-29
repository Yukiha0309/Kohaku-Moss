"""Optional analysis of dense MOSS checkpoints. No changes to upstream sources."""

import re
from functools import lru_cache
from pathlib import Path


def source(v):
    root = Path(v["weights"]).expanduser()
    file = (
        root
        / "diffusion_models"
        / (v["transformer"] or f"moss_image_{v['variant']}_bf16.safetensors")
    )
    if (
        not v["transformer"]
        and (
            file.parent / f"moss_image_{v['variant']}_int8_convrot.safetensors"
        ).exists()
    ):
        raise ValueError("请明确选择 BF16 DiT 再使用分层策略。")
    if not file.is_file() or file.suffix.lower() != ".safetensors":
        raise ValueError("分层策略要求选择 ComfyUI 格式的单文件 BF16 DiT。")
    return file.resolve()


@lru_cache(maxsize=3)
def profile(file, size, mtime):
    from safetensors import safe_open

    rows = []
    with safe_open(str(file), framework="pt", device="cpu") as model:
        keys = set(model.keys())
        ids = sorted(
            int(m[1])
            for name in keys
            if (m := re.fullmatch(r"layers\.(\d+)\.proj\.o\.weight", name))
        )
        if len(ids) < 4 or ids != list(range(len(ids))):
            raise ValueError("需要具有连续 MOSS layers 的原始 BF16 底模。")
        for i in ids:
            path = f"layers.{i}.proj."
            scores = {}
            for part in ["o", "qkv"]:
                sl = model.get_slice(path + part + ".weight")
                if sl.get_dtype() != "BF16":
                    raise ValueError("此策略只支持未量化的 BF16 模型。")
                # The first segment of the fused matrix is Q. Sample full
                # rows to preserve the per-row scales of the actual INT8 format.
                n = sl.get_shape()[1]
                start = (i * 31) % (n - 64)
                w = sl[start : start + 64, :].float()
                scale = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
                residue = w - (w / scale).round() * scale
                scores["q" if part == "qkv" else "o"] = float(
                    residue.norm() / w.norm().clamp_min(1e-12)
                )
                if part == "o":
                    cov = w @ w.T
                    # Participation ratio of squared singular values on this sketch.
                    complexity = float(
                        cov.trace().square() / cov.square().sum().clamp_min(1e-20)
                    )
            rows.append((complexity, scores))
    return rows


def stratify(scores, rank):
    if rank < 8 or rank % 4:
        raise ValueError("分层 Rank 需要至少 8 且为 4 的倍数。")
    delta = max(4, round(rank / 16) * 4)
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ranks = [rank] * len(scores)
    for i in range(len(order) // 4):
        lo, hi = order[i], order[-1 - i]
        if scores[hi] > scores[lo]:
            ranks[lo] -= delta
            ranks[hi] += delta
    return ranks


def plan(v):
    mix, auto = v["protect"] == "auto", v["rank_plan"] == "auto"
    adaptive = v["protect"] in ("adaptive", "adaptive2")
    if not (mix or auto or adaptive):
        return {}
    if adaptive:
        from adaptive import validate

        validate(v)
        if not v.get("_calibration"):
            raise ValueError("当前训练方案需要先进行逐层校准。")
        data = v["_calibration"]
        args = data, v["bf16_mib"], int(v["stream_resident"])
        if v["protect"] == "adaptive2":
            from mixed_precision import choose_v2

            selection = choose_v2(*args, joint=v["slot_plan"] == "joint")
        else:
            from adaptive import choose

            selection = choose(*args)
        if not auto:
            return dict(
                depth=data["depth"], projection="", ranks=[], adaptive=selection
            )
    if (
        v["algorithm"] != "lora"
        or v["precision"] != "bf16"
        or v["train_text_refiner"] == "True"
    ):
        raise ValueError("分层策略仅支持 BF16 LoRA 且不训练文本精炼层。")
    if auto and v["init_from"].strip():
        raise ValueError("分层 Rank 暂不支持继承权重，请新建训练。")
    if mix and v["base_precision"] != "int8":
        raise ValueError("混合精度保护要求基础精度为 int8。")
    file = source(v)
    st = file.stat()
    import torch

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads, 4))
        rows = profile(file, st.st_size, st.st_mtime_ns)
    finally:
        torch.set_num_threads(threads)
    risk = {part: sum(r[1][part] for r in rows) / len(rows) for part in ["q", "o"]}
    result = dict(
        depth=len(rows),
        projection=max(risk, key=risk.get) if mix else "",
        risk=risk,
        ranks=stratify([r[0] for r in rows], int(v["dim"])) if auto else [],
    )
    if adaptive:
        result["adaptive"] = selection
    return result


def emit(v, cfg, folder):
    import engine_plus

    info = plan(v)
    runtime = engine_plus.options(v, cfg)
    if runtime.get("tail_pct") or v.get("_keep_text"):
        runtime["keep_text"] = True
    if runtime.get("compensate") or runtime.get("keep_text") or runtime.get("mixed2"):
        from mixed_precision import original_model

        runtime["original"] = original_model(source(v))
        if (
            runtime.get("keep_text")
            and len(info.get("adaptive", {}).get("selected", ()))
            == 6 * runtime["original"]["depth"]
        ):
            # A two-slot ring can fit every BF16 projection in the swap
            # buffers. There is no INT8 operand left for the upstream binder.
            cfg["INT8_COMPUTE"] = False
            cfg.pop("INT8_DGRAD", None)
            runtime["all_dense"] = True
    if runtime:
        info["runtime"] = runtime
    if v["cuda_rows"] == "verified":
        info["cuda_rows"] = True
    for key in ("dx_kernel", "attn_grad"):
        if v[key] == "verified":
            info[key] = True
    if not info:
        return {}
    from core import write

    if info.get("ranks"):
        import toml

        from kohakumoss.adapters.build.presets import JOINT_ATTN, JOINT_MLP

        mapping = {
            f"layers[.]{i}[.]proj[.](q|k|v|o|ffn_up_gate|ffn_down)$": dict(
                dim=r, alpha=r * float(v["alpha"]) / int(v["dim"])
            )
            for i, r in enumerate(info["ranks"])
        }
        file = folder / "ranks.toml"
        file.write_text(
            toml.dumps(
                dict(target_name=[JOINT_ATTN, JOINT_MLP], name_algo_map=mapping)
            ),
            encoding="utf8",
        )
        cfg["PRESET"] = str(file)
    write(folder / "layer_plan.json", info)
    return info


def install(folder):
    """Process-local interception shared by deferred loading and quantization."""
    import importlib
    import json

    info = json.loads((Path(folder) / "layer_plan.json").read_text(encoding="utf8"))
    if info.get("cuda_rows"):
        import cuda_rows

        cuda_rows.install(folder)
    if info.get("dx_kernel") or info.get("attn_grad"):
        import backward_engine

        backward_engine.install(folder, info)
    runtime = info.get("runtime", {})
    control = None
    if runtime:
        import engine_plus

        control = engine_plus.install(folder, runtime, info.get("adaptive"))
    if "projection" not in info and not runtime.get("keep_text"):
        return control
    protected = info.get("projection", "")
    if protected not in ("q", "o", ""):
        raise ValueError("Invalid projection")
    selected = set()
    if info.get("adaptive"):
        from adaptive import install_ring

        if not runtime.get("mixed2"):
            install_ring(info["adaptive"])
        selected = set(info["adaptive"]["selected"])
    if protected or selected or runtime.get("keep_text"):
        mod = importlib.import_module("kohakumoss.memory.apply")
        original = mod.default_filter

        def filter_factory(*args, **kwargs):
            base = original(*args, **kwargs)

            def accept(name, linear):
                if runtime.get("keep_text") and not re.fullmatch(
                    r"layers\.\d+\.proj\.(q|k|v|o|ffn_up_gate|ffn_down)", name
                ):
                    return False
                if name in selected or (
                    protected and re.fullmatch(r"layers\.\d+\.proj\." + protected, name)
                ):
                    return False
                return base(name, linear)

            return accept

        mod.default_filter = filter_factory
    if "projection" not in info:
        return control
    net = importlib.import_module("kohakumoss.adapters.build.network")
    restore = net.Deferred.restore

    def checked(self, lyco, linear):
        restore(self, lyco, linear)
        m = re.search(r"layers_(\d+)_proj_(\w+)$", lyco.lora_name)
        if not m:
            return
        i, kind = int(m[1]), m[2]
        if info["ranks"] and info["ranks"][i] != lyco.lora_dim:
            raise RuntimeError(
                f"层 {i} {kind} Rank 应为 {info['ranks'][i]}，实际为 {lyco.lora_dim}。"
            )
        from kohakumoss.offload.weights.streamed_weights import StreamedWeight

        dense = kind == protected or f"layers.{i}.proj.{kind}" in selected
        if dense and type(linear.base) not in (type(None), StreamedWeight):
            raise RuntimeError("受保护投影仍处于量化状态。")
        if i in (0, info["depth"] - 1) and kind in ("o", "q"):
            print(
                "[Kohaku] layer",
                i,
                kind,
                "rank",
                lyco.lora_dim,
                "storage",
                type(linear.base).__name__,
                flush=True,
            )

    net.Deferred.restore = checked
    print("[Kohaku] projection", protected, "ranks", info["ranks"], flush=True)
    return control


def wrap(commands, folder, info):
    # Only the train process receives the bridge's pause variables. Keep this
    # bootstrap in the replayable command even when every optimization is off.
    if not commands or commands[-1][0] != "train":
        return commands
    cmd = commands[-1][1]
    idx = cmd.index("-c") + 1
    prefix = "import sys;sys.path.insert(0,'launcher');import formal_pause;"
    if info:
        prefix += f"from layer_plan import install;formal_pause.install(install({str(folder)!r}));"
    else:
        prefix += "formal_pause.install();"
    cmd[idx] = prefix + cmd[idx]
    return commands


def slots(v):
    """One preflight estimate, then actual trials test nearby budgets."""
    import torch

    if Path(__file__).with_name("desktop_gpu.py").is_file():
        from desktop_gpu import detect
    else:
        from frontend.desktop_gpu import detect
    if v["algorithm"] == "full":
        raise ValueError("自动驻留仅支持适配器训练。")
    info = detect(v["weights"], v["transformer"], v["variant"], False)
    if not info:
        raise ValueError("请先选择可读取的 DiT 权重。")
    if v["protect"] in ("adaptive", "adaptive2") and info.stored != "BF16":
        raise ValueError("逐层校准仅适用于未量化的 BF16 DiT。")
    free, total = torch.cuda.mem_get_info(0)
    return slot_budget(v, info, free, total)


def slot_budget(v, info, free, total):
    """Same allocation rule for the CUDA worker and the CPU-only live preview."""
    dim = info.dim
    size = (4 * dim * dim + 3 * dim * info.ffn) * (
        2 if v["base_precision"] in ("compute", "auto") else 1
    )
    if v["protect"] == "auto":
        size += dim * dim
    # Reserve activation, workspace, adapter and display headroom before placing the ring.
    budget = (
        int(v["max_tokens"])
        if v["batching"] == "tokens"
        else int(v["batch_size"])
        * ((int(v["target_area"] or int(v["resolution"]) ** 2) // 256) + 512)
    )
    reserve = (
        3.35 + budget / 4100 + int(v["dim"]) / 64 + total / 2**30 * 0.075
    ) * 2**30
    if v["slot_plan"] in ("dynamic", "joint"):
        import engine_plus

        margin = (
            engine_plus.integer(v, "reserve_mib", "预留显存（MiB）", 512, 65536) * 2**20
        )
        reserve += max(0, margin - total * 0.075)
        if free - reserve < size * 2:
            raise ValueError(
                "按当前空闲显存，动态驻留不足两个槽位。请减小 Token 上限或预留目标。"
            )
    if v["protect"] in ("adaptive", "adaptive2"):
        reserve += int(v["bf16_mib"]) * 2**20
        if free - reserve < size * 2:
            raise ValueError(
                "按当前空闲显存，额外 BF16 预算过高。请减小预算或 Token 数。"
            )
    n = max(2, min(info.depth, int((free - reserve) / size)))
    return dict(
        n=n,
        free=free / 2**30,
        reserve=reserve / 2**30,
        per=size / 2**20,
        depth=info.depth,
    )


def auto(v):
    if v["slot_plan"] not in ("auto", "dynamic", "joint"):
        return v, None
    estimate = slots(v)
    return apply_ceiling(v, estimate)


def apply_ceiling(v, estimate):
    if v["slot_plan"] in ("dynamic", "joint"):
        if not v["stream_resident"].isdigit() or int(v["stream_resident"]) < 2:
            raise ValueError("动态驻留的起始槽位至少为 2。")
        estimate["n"] = min(estimate["n"], int(v["stream_resident"]))
    return dict(v, stream_override="ring", stream_resident=str(estimate["n"])), estimate
