"""Job-scoped training options. UI imports this module without torch."""

import atexit
import json
from pathlib import Path

DEFAULTS = dict(
    fwd_kernel="off",
    opt_fuse="off",
    lr_control="fixed",
    lr_window="32",
    lr_floor="50",
    attn_reuse="off",
    reuse_mib="1024",
    reserve_mib="1024",
    token_plan="fixed",
    pack_window="64",
    residual="off",
    refine="off",
    refine_pct="20",
    mlp_kernel="off",
    lora_kernel="off",
    checkpoint_plan="off",
    retain_mib="768",
)
ADVANCED = dict(
    residual="mse",
    refine="tail",
    mlp_kernel="verified",
    lora_kernel="verified",
    checkpoint_plan="selective",
)
ADAPTIVE = ("adaptive", "adaptive2")
DYNAMIC = ("dynamic", "joint")
MODES = dict(
    fwd_kernel="verified",
    opt_fuse="verified",
    lr_control="feedback",
    attn_reuse="adaptive",
    token_plan="adaptive",
)


def enabled(v):
    return (
        v["slot_plan"] in DYNAMIC
        or v["protect"] == "adaptive2"
        or any(v[k] == mode for k, mode in {**MODES, **ADVANCED}.items())
    )


def validate_residency(v):
    if v["slot_plan"] in DYNAMIC and v["protect"] == "adaptive":
        raise ValueError(
            "原版逐层校准绑定槽位，请选择混合精度 2.0 或改用固定驻留、开训前估算。"
        )
    if v["slot_plan"] == "dynamic" and v["protect"] == "adaptive2":
        raise ValueError("混合精度 2.0 的动态驻留请选择联合调度。")


def integer(v, key, caption, low, high):
    x = v[key]
    if not x.isascii() or not x.isdigit() or len(x) > 8 or not low <= int(x) <= high:
        raise ValueError(f"{caption}请填写 {low} 至 {high} 的整数。")
    return int(x)


def options(v, cfg):
    if any(
        v[k] not in (mode, DEFAULTS[k]) for k, mode in {**MODES, **ADVANCED}.items()
    ):
        raise ValueError("训练优化选项无效。")
    if not enabled(v):
        return {}
    info = {}
    dynamic = v["slot_plan"] in DYNAMIC
    reuse = v["attn_reuse"] == "adaptive"
    selective = v["checkpoint_plan"] == "selective"
    progressive = v["refine"] == "tail"
    if v["slot_plan"] == "joint":
        info["joint"] = True
    if v["residual"] == "mse" or progressive or v["protect"] == "adaptive2":
        if not (
            v["precision"] == "bf16"
            and v["base_precision"] == "int8"
            and v["algorithm"] == "lora"
            and v["transformer"]
            and v["train_text_refiner"] == "False"
        ):
            raise ValueError(
                "精度优化需要明确选择原始 BF16 DiT、BF16 LoRA、INT8 基础精度并关闭文本精炼层。"
            )
        if v["residual"] == "mse":
            info["compensate"] = True
        if v["protect"] == "adaptive2":
            info["mixed2"] = True
        if progressive:
            if v["protect"] == "adaptive":
                raise ValueError("渐进精度请搭配混合精度 2.0 或按基础精度训练。")
            info["tail_pct"] = integer(v, "refine_pct", "BF16 收尾占比（%）", 1, 99)
            if int(cfg["STEPS"]) < 2:
                raise ValueError("渐进精度至少需要两个训练步。")
    for kind in ("mlp_kernel", "lora_kernel"):
        if v[kind] == "verified":
            if v["algorithm"] != "lora" or v["precision"] != "bf16":
                raise ValueError("MLP 与 LoRA 融合内核需要 BF16 LoRA 训练。")
            info[kind] = True
            info["fusion_tokens"] = (
                int(cfg["MAX_TOKENS"]) if v["batching"] == "tokens" else 8192
            )
    if selective:
        info["retain_mib"] = integer(v, "retain_mib", "保留激活上限（MiB）", 64, 32768)
    if (
        (progressive or info.get("mixed2"))
        and v["slot_plan"] != "auto"
        and (cfg.get("MEMORY_OVERRIDES", {}).get("stream") != "ring")
    ):
        raise ValueError("混合精度 2.0 与渐进精度需要 ring 加载或自动驻留。")
    if v["fwd_kernel"] == "verified":
        if not (
            v["precision"] == "bf16"
            and v["base_precision"] == "int8"
            and v["int8_compute"] == "on"
        ):
            raise ValueError("融合前向需要 BF16 训练、INT8 底模并启用 INT8 矩阵计算。")
        info["fwd_kernel"] = True
        info["fwd_tokens"] = (
            int(cfg["MAX_TOKENS"]) if v["batching"] == "tokens" else 16384
        )
    if v["token_plan"] == "adaptive":
        if v["batching"] != "tokens" or v["cache"] != "offline":
            raise ValueError("自适应组批需要按 Token 组批和离线缓存。")
        cfg["TOKEN_BUDGET"] = "exact"
        info["pack_window"] = integer(v, "pack_window", "组批窗口", 8, 256)
    if dynamic or reuse or selective or progressive:
        if (
            v["algorithm"] == "full"
            or v["cache"] != "offline"
            or v["batching"] != "tokens"
        ):
            raise ValueError(
                "显存调度、复用、选择性检查点与渐进精度需要离线缓存、Token 组批的适配器训练。"
            )
        info["reserve_mib"] = integer(v, "reserve_mib", "预留显存（MiB）", 512, 65536)
        info["max_tokens"] = int(cfg["MAX_TOKENS"])
    if dynamic:
        validate_residency(v)
        if cfg.get("MEMORY_OVERRIDES", {}).get("stream") != "ring":
            raise ValueError("动态驻留需要 ring 流式加载。")
        info["dynamic"] = True
    if reuse:
        if v["precision"] != "bf16" or v["kernel"] != "auto":
            raise ValueError("Attention 复用需要 BF16 训练、自动注意力内核。")
        info["reuse_mib"] = integer(
            v, "reuse_mib", "Attention 复用上限（MiB）", 64, 32768
        )
    if v["opt_fuse"] == "verified" or v["lr_control"] == "feedback":
        if (
            v["algorithm"] == "full"
            or v["step_sync"] != "step"
            or v["optimizer"] != "adamw"
        ):
            raise ValueError(
                "反馈学习率与融合更新需要 AdamW、逐步同步，适用于适配器训练。"
            )
        if v["opt_fuse"] == "verified":
            info["opt_fuse"] = True
            info["clip"] = float(cfg.get("GRAD_CLIP", 1.0))
        if v["lr_control"] == "feedback":
            info["lr"] = dict(
                window=integer(v, "lr_window", "学习率观察窗口", 4, 256),
                floor=integer(v, "lr_floor", "学习率下限（%）", 10, 95) / 100,
                warmup=int(cfg["SCHEDULE"].get("warmup", 0)),
            )
    return info


def install(folder, info, selection=None):
    import torch

    from kohakumoss.training.drivers import native
    from kohakumoss.training.optim.bundle.base import Bundle

    report = {}
    dest = Path(folder) / "runtime.json"

    def save():
        tmp = dest.with_suffix(".tmp")
        try:
            tmp.write_text(
                json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                encoding="utf8",
            )
            tmp.replace(dest)
        except (OSError, ValueError) as exc:
            print("[Kohaku] runtime report", str(exc), flush=True)

    if info.get("original"):
        from mixed_precision import verify_model

        verify_model(info["original"])
    if info.get("compensate"):
        import quant_residual

        quant_residual.install(report.setdefault("residual", {}))
    if info.get("pack_window"):
        from token_packing import Packing

        Packing(info["pack_window"], report.setdefault("tokens", {})).install()

    fusion = None
    for name in ("fwd_kernel", "opt_fuse"):
        if not info.get(name):
            continue
        row = report[name] = dict(checks=[], hits=0, fallback=0)
        try:
            if (
                not torch.cuda.is_available()
                or torch.cuda.get_device_capability()[0] < 8
            ):
                raise RuntimeError("CUDA SM80+ required")
            if name == "fwd_kernel":
                import forward_mm

                forward_mm.install(row, info.get("fwd_tokens", 16384))
            else:
                import fused_update

                check = fused_update.probe()
                row["checks"].append(check)
                if check["enabled"]:
                    fusion = fused_update
        except Exception as exc:
            row["reason"] = type(exc).__name__
            for check in row["checks"]:
                check["enabled"] = False
            print("[Kohaku]", name, "native fallback", str(exc)[:260], flush=True)
        print("[Kohaku]", name, row, flush=True)
        torch.cuda.empty_cache()

    if info.get("lr") or fusion:
        init = Bundle.__init__

        def initialize(bundle, *args, **kwargs):
            init(bundle, *args, **kwargs)
            if (
                type(bundle) is not Bundle
                or type(bundle.optimizer) is not torch.optim.AdamW
            ):
                for key in ("lr", "opt_fuse"):
                    if key in info:
                        report.setdefault(key, {})["reason"] = "保留训练器当前优化器"
                return
            if fusion:
                fusion.connect(
                    bundle, kwargs.get("grad_clip", info["clip"]), report["opt_fuse"]
                )
            if info.get("lr"):
                import feedback_lr

                feedback_lr.connect(
                    bundle,
                    feedback_lr.Feedback(**info["lr"]),
                    report.setdefault("lr", {}),
                )

        Bundle.__init__ = initialize

    if info.get("mlp_kernel") or info.get("lora_kernel"):
        from adapter_fusion import Fusion

        Fusion(info, report).install()
    if info.get("dynamic") or info.get("tail_pct"):
        from precision_stream import track_offload

        track_offload()
    precision = None
    if info.get("mixed2") or info.get("tail_pct"):
        from precision_stream import PrecisionStream

        precision = PrecisionStream(info, selection, report.setdefault("precision", {}))
        precision.install()
    control = None
    if "reserve_mib" in info or precision:
        from live_memory import Controller

        if "reserve_mib" in info:
            control = Controller(info, report.setdefault("memory", {}))
            if precision:
                precision.controller = control
                if selection:
                    control.mixed_budget = selection["budget"]
            if info.get("dynamic"):
                control.install(capture_ring=precision is None)
        cache = None
        if info.get("reuse_mib"):
            from attention_reuse import Reuse

            cache = Reuse(report.setdefault("reuse", {}))
            cache.install()
        selective = None
        if info.get("retain_mib"):
            from selective_blocks import Selective

            selective = Selective(report.setdefault("checkpoint", {}))
            selective.install()
        group_runner = native.NativeDriver.run_group

        def run_group(driver, step, group, count, bundle, state, ema=None):
            if precision:
                precision.before(driver, state.step)
            budget = control.before(driver.device, group, state.step) if control else 0
            args = (driver, step, group, count, bundle, state, ema)
            from contextlib import ExitStack

            with ExitStack() as stack:
                if control and control.transfer:
                    control.transfer.begin(control.ring, driver.device)
                    stack.callback(control.transfer.end, driver.device)
                if cache:
                    stack.enter_context(cache.training(budget))
                if selective:
                    stack.enter_context(selective.training(control.retain))
                out = group_runner(*args)
            if control:
                control.after(
                    driver.device,
                    (cache.peak if cache else 0) + (selective.peak if selective else 0),
                )
            if precision:
                precision.after()
            return out

        native.NativeDriver.run_group = run_group

    finish = native.finish_step
    saved_changes = (0, 0)

    def update(state, group, bundle, ema, runner, out):
        nonlocal saved_changes
        try:
            finish(state, group, bundle, ema, runner, out)
        finally:
            # The pause callback exits after incrementing this completed step.
            # The atexit report must include it even when training unwinds.
            report["step"] = state.step
        changes = tuple(report.get(k, {}).get("changes", 0) for k in ("memory", "lr"))
        if state.step <= 8 or state.step % 5 == 0 or changes != saved_changes:
            save()
            saved_changes = changes

    native.finish_step = update
    save()
    atexit.register(save)
    return control
