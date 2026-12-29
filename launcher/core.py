"""Kohaku 2 desktop model. Only the Windows process host and worker import this file."""

import json
import math
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

import engine_plus

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if Path(__file__).with_name("desktop_backend.py").is_file():
    import desktop_backend as backend
    import desktop_presets as presets
    from desktop_sample_config import prompt_rows
else:
    from frontend import desktop_backend as backend
    from frontend import desktop_presets as presets
    from frontend.desktop_sample_config import prompt_rows

STATE = ROOT / "runs" / ".kohaku2"
PROFILE = STATE / "profile.json"
read = backend.read_json
write = backend.write_json
EXTRAS = dict(
    **engine_plus.DEFAULTS,
    dataset="",
    weights="",
    output="",
    run_name="moss-01",
    metrics="debug",
    int8_compute="off",
    int8_dgrad="int8",
    sample_batch="2",
    sample_columns="0",
    sample_at_start="off",
    fused_qkv="off",
    init_from="",
    grad_acc="1",
    step_sync="step",
    save_format="both",
    kernel="auto",
    test_steps="4",
    rank_plan="fixed",
    loraplus_ratio="1",
    protect="off",
    cuda_rows="off",
    dx_kernel="off",
    attn_grad="off",
    bf16_mib="512",
    slot_plan="fixed",
    trigger="",
    split_pct="10",
    compare_formats="off",
    error_limit="4",
)
FIELDS = set(presets.FIXED_8GB) | set(EXTRAS)
PAIR = "kohaku_pair"


def optimizer_choices():
    # The settings worker runs without torch. The training worker imports the factory.
    choices = list(presets.OPTIMIZERS)
    if Path(__file__).with_name("kohaku_pair.py").is_file() and PAIR not in choices:
        choices.append(PAIR)
    return choices


def defaults(values=None):
    v = {**presets.FIXED_8GB, **EXTRAS}
    if values:
        v.update(
            {k: str(x) for k, x in values.items() if k in FIELDS and x is not None}
        )
        if "sample_prompts" in values:
            v["sample_prompts"] = json.dumps(prompt_rows(values), ensure_ascii=False)
    return v


def settings():
    saved = read(PROFILE).get("form")
    legacy = read(backend.SETTINGS).get("form", {})
    v = defaults(saved or legacy)
    if (
        saved
        and saved.get("pair_demo") is True
        and v["algorithm"] == "lora"
        and PAIR in optimizer_choices()
    ):
        v["optimizer"] = PAIR
    if not v["weights"]:
        models = read(ROOT / ".km" / "models.json")
        variant = str(models.get("model", "")).split("-")[0]
        if (
            variant in ("base", "sft")
            and models.get("path")
            and models.get("transformer")
        ):
            v.update(
                weights=models["path"],
                transformer=models["transformer"],
                variant=variant,
            )
    if v["run_name"]:
        dest = Path(v["output"] or ROOT / "runs" / "moss")
        name = v["run_name"]
        if (dest / name).exists():
            v["run_name"] = (
                re.sub(r"_\d{4}_\d{6}$", "", name)[:70]
                + "_"
                + datetime.now().strftime("%m%d_%H%M%S")
            )
    return v


def save_profile(v):
    data = read(PROFILE)
    previous = {x for x in data.get("outputs", []) if isinstance(x, str)}
    if v["output"]:
        previous.add(str(Path(v["output"]).expanduser().resolve()))
    # The unmodified 2.3.0 launcher ignores this demo-only field. The job
    # request and pause ticket still record the real optimizer name.
    if v.get("optimizer") == PAIR:
        v = dict(v, optimizer="adamw", pair_demo=True)
    write(PROFILE, dict(form=v, outputs=sorted(previous)))


def config(v):
    # Cache checks and metadata operations do not call layer_plan.auto().
    # Use the same streaming layout there without querying available VRAM.
    if v["slot_plan"] in engine_plus.DYNAMIC:
        v = dict(v, stream_override="ring")
    pair = v["optimizer"] == PAIR
    if pair:
        if PAIR not in optimizer_choices():
            raise ValueError("Kohaku Pair 组件缺失，请修复程序或改用 AdamW。")
        if v["algorithm"] != "lora":
            raise ValueError("Kohaku Pair 仅适用于标准 LoRA。")
        if v["step_sync"] != "step":
            raise ValueError("Kohaku Pair 需要将优化器同步设为逐步同步。")
    # The compatibility form only knows upstream names. Never let arbitrary
    # dotted paths from a desktop profile reach the trainer's plugin loader.
    cfg, path = backend.build_config(dict(v, optimizer="adamw") if pair else v)
    if pair:
        cfg["OPTIMIZER"] = "kohaku_pair.build"
    # Only standard AdamW can stream its state. Other optimizers own their
    # GPU state, even with low-memory profiles and ring-loaded model blocks.
    if v["optimizer"] != "adamw":
        cfg.setdefault("MEMORY_OVERRIDES", {})["optim_state"] = "gpu"
        if v["optimizer"] in ("muon", PAIR):
            # The low/minimal presets assume per-parameter fused AdamW steps.
            cfg["MEMORY_OVERRIDES"]["fused_step"] = False
    ratio = v.get("loraplus_ratio", "1")
    if ratio not in ("1", "2", "4", "8", "16"):
        raise ValueError("LoRA+ 倍率可选 1、2、4、8 或 16。")
    if ratio != "1":
        if v["algorithm"] != "lora" or v["optimizer"] not in (
            "adamw",
            "adamw16",
            "adamw8bit",
            "adamw8bit_kernel",
        ):
            raise ValueError("LoRA+ 需要 LoRA 和 AdamW 系列优化器，或将倍率设为 1。")
        if v["opt_fuse"] == "verified":
            raise ValueError(
                "LoRA+ 使用两组学习率，请将「AdamW 融合更新」设为「训练器默认」。"
            )
        cfg["LORAPLUS_RATIO"] = float(ratio)
    if (
        v["protect"] not in ("off", "auto", *engine_plus.ADAPTIVE)
        or v["cuda_rows"] not in ("off", "verified")
        or v["dx_kernel"] not in ("off", "verified")
        or v["attn_grad"] not in ("off", "verified")
        or v["rank_plan"] not in ("fixed", "auto")
        or v["slot_plan"] not in ("fixed", "auto", *engine_plus.DYNAMIC)
    ):
        raise ValueError("无效分层设置。")
    if v["dx_kernel"] == "verified" and v["int8_dgrad"] != "int8":
        raise ValueError(
            "融合矩阵反向只支持 INT8 反向计算。选择 16 位反向时请切回原生矩阵内核。"
        )
    if v["attn_grad"] == "verified" and (
        v["kernel"] != "auto" or v["precision"] != "bf16"
    ):
        raise ValueError("实验注意力反向需要 BF16 训练精度和自动注意力内核。")
    if (v["cuda_rows"] == "verified" or v["dx_kernel"] == "verified") and (
        v["int8_compute"] != "on"
        or v["base_precision"] != "int8"
        or v["precision"] != "bf16"
    ):
        raise ValueError(
            "自研 INT8 内核需要 BF16 训练精度、INT8 基础精度，且开启 INT8 矩阵计算。"
        )
    if v["metrics"] not in ("train", "bench", "debug"):
        raise ValueError("请选择有效的显存记录等级。")
    if v["int8_compute"] == "on" and (
        v["base_precision"] not in ("int8", "auto") or v["algorithm"] == "full"
    ):
        raise ValueError("INT8 计算需要 INT8 底模，请检查基础精度和模型。")
    cfg.update(
        METRICS_LEVEL=v["metrics"],
        GRAD_ACC=presets.integer(v, "grad_acc", 1),
        INT8_COMPUTE=v["int8_compute"] == "on",
        SAMPLE_BATCH=presets.integer(v, "sample_batch"),
        SAMPLE_COLUMNS=presets.integer(v, "sample_columns"),
        SAMPLE_AT_START=v["sample_at_start"] == "on" and cfg["SAMPLE_EVERY"] > 0,
        SAVE_FUSED_QKV={"auto": "auto", "on": True, "off": False}[v["fused_qkv"]],
        SAVE_FORMAT=v["save_format"],
        STEP_SYNC=v["step_sync"],
    )
    if cfg["INT8_COMPUTE"]:
        cfg["INT8_DGRAD"] = v["int8_dgrad"]
    if v["kernel"] not in ("auto", "eager"):
        raise ValueError("注意力内核请选择自动或 PyTorch SDPA。")
    if v["kernel"] != "auto":
        cfg["KERNELS"] = {"attention_varlen": v["kernel"]}
    ckpt = v["init_from"].strip()
    if ckpt:
        p = Path(ckpt).expanduser().resolve()
        if not (p / "trainable.safetensors").is_file():
            raise ValueError(
                "要继承权重，请选择包含 trainable.safetensors 的检查点目录。"
            )
        cfg["INIT_FROM"] = str(p)
    engine_plus.options(v, cfg)
    return cfg, path


def finite(x):
    return isinstance(x, (float, int)) and math.isfinite(x)


def metrics(folder):
    f = folder / "metrics.jsonl"
    items = []
    try:
        with f.open(encoding="utf8", errors="replace") as log:
            for line in log:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and finite(row.get("step")):
                    items.append({k: x for k, x in row.items() if finite(x)})
    except OSError:
        pass
    return items


def peak(rows, k):
    return max((r[k] for r in rows if k in r), default=None)


def summary(folder, cfg=None, detail=False):
    cfg = cfg or read(folder / "config.json")
    status = read(folder / backend.STATUS_FILE)
    rows = metrics(folder)
    last = rows[-1] if rows else {}
    state = status.get("state") or (
        "completed" if last.get("step", 0) >= cfg.get("STEPS", 1) else "unknown"
    )
    paths = [
        folder / "metrics.jsonl",
        folder / backend.STATUS_FILE,
        folder / "config.json",
    ]
    stamp = max(
        [folder.stat().st_mtime] + [p.stat().st_mtime for p in paths if p.exists()]
    )
    out = dict(
        name=folder.name,
        path=str(folder),
        state=state,
        stage=status.get("stage", ""),
        last=last,
        step=last.get("step", 0),
        steps=cfg.get("STEPS", 0),
        updated=stamp,
        algo="DoRA" if cfg.get("DORA") else str(cfg.get("ALGO", "")).upper(),
        dim=cfg.get("DIM"),
        area=cfg.get("TARGET_AREA"),
        precision=cfg.get("BASE_PRECISION"),
        peak=peak(rows, "vram_peak_alloc"),
        devicePeak=peak(rows, "vram_device"),
        reserved=peak(rows, "vram_peak_reserved"),
        level=cfg.get("METRICS_LEVEL"),
    )
    if detail:
        from guidance import safe_snapshot, tracker_for

        if (folder / "runtime.json").is_file():
            out["runtime"] = read(folder / "runtime.json")
        out["guide"] = safe_snapshot(
            tracker_for(folder, cfg), out.get("runtime"), final=True
        )
        out["curve"] = [
            [r["step"], r.get("loss"), r.get("tokens_per_s"), r.get("vram_device")]
            for r in rows[-800:]
        ]
        out["log"] = tail(folder / "desktop_training.log") or tail(folder / "log.txt")
        out["checkpoints"] = [
            str(c.parent)
            for c in sorted(
                (folder / "checkpoints").glob("step_*/trainable.safetensors"),
                reverse=True,
            )
            if not c.parent.name.endswith(".partial")
        ]
        out["exports"] = [p.name for p in (folder / "export").glob("*.safetensors")]
        out["samples"] = [
            str(d)
            for d in sorted((folder / "samples").glob("step_*"), reverse=True)
            if d.is_dir()
        ]
        out["durations"] = read(folder / "kohaku_times.json")
        if (folder / "log.txt").is_file():
            with (folder / "log.txt").open(encoding="utf8", errors="replace") as f:
                seconds = [
                    float(t)
                    for line in f
                    for t in re.findall(r"generate: \d+ image\(s\) in ([\d.]+) s", line)
                ]
            if seconds:
                out["durations"]["sampling"] = sum(seconds)
    return out


def tail(path, limit=7000):
    try:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - limit))
            return f.read().decode("utf8", "replace")
    except OSError:
        return ""


def folders():
    paths = set(backend.run_directories())
    for output in read(PROFILE).get("outputs", []):
        try:
            paths.update(d.resolve() for d in Path(output).iterdir() if d.is_dir())
        except OSError:
            pass
    return [
        p for p in paths if (p / "config.json").is_file() and (p / "config.py").exists()
    ]


def history():
    result = []
    for p in folders():
        try:
            if "STEPS" in read(p / "config.json"):
                result.append(summary(p))
        except (OSError, TypeError, ValueError):
            continue
    return sorted(result, key=lambda r: r["updated"], reverse=True)


def trials(v, tune):
    if not tune:
        return [("当前配置", v)]
    if v["protect"] in engine_plus.ADAPTIVE:
        raise ValueError(
            "逐层校准绑定了当前训练参数，请先用短训验证。跨格式调优前请关闭逐层校准。"
        )
    if v["refine"] == "tail" or v["residual"] != "off":
        raise ValueError(
            "收尾阶段和残差补偿会改变精度路径，请用当前配置短训，跨格式调优前请先关闭。"
        )
    if v["batching"] != "tokens" or v["algorithm"] == "full":
        raise ValueError("自动调优支持 Token 组批的 LoRA / DoRA。")
    if Path(__file__).with_name("desktop_gpu.py").is_file():
        from desktop_gpu import detect
    else:
        from frontend.desktop_gpu import detect
    model = detect(v["weights"], v["transformer"], v["variant"], False)
    cap = model.depth if model else 40
    n = min(cap, presets.integer(v, "stream_resident", 2))
    t = presets.token_budget(v)
    base = dict(v, stream_override="ring", stream_resident=str(n))
    candidates = [
        ("当前配置", v),
        (
            "省显存",
            dict(
                base,
                stream_resident=str(max(2, int(n * 0.65))),
                max_tokens=str(max(2, int(t * 0.86))),
            ),
        ),
        (
            "高吞吐",
            dict(
                base,
                stream_resident=str(min(cap, n + max(2, n // 8))),
                max_tokens=str(int(t * 1.25)),
            ),
        ),
    ]
    if v["cuda_rows"] == "verified":
        candidates.insert(1, ("原生行量化", dict(v, cuda_rows="off")))
    if (
        v["fwd_kernel"] == "verified"
        or v["opt_fuse"] == "verified"
        or v["attn_reuse"] == "adaptive"
    ):
        candidates.insert(
            1,
            (
                "原生前向与更新",
                dict(v, fwd_kernel="off", opt_fuse="off", attn_reuse="off"),
            ),
        )
    if v["dx_kernel"] == "verified" or v["attn_grad"] == "verified":
        candidates.insert(1, ("原生反向", dict(v, dx_kernel="off", attn_grad="off")))
    import precision_lab

    if v["base_precision"] == "int8" or v["compare_formats"] == "on":
        for title, enabled, dgrad in [
            ("INT8 权重", "off", "int8"),
            ("INT8 · 16 位反向", "on", "16bit"),
            ("INT8 · 8 位反向", "on", "int8"),
        ]:
            form = dict(
                v, base_precision="int8", int8_compute=enabled, int8_dgrad=dgrad
            )
            if enabled == "off":
                form["cuda_rows"] = "off"
                form["fwd_kernel"] = "off"
            if enabled == "off" or dgrad != "int8":
                form["dx_kernel"] = "off"
            if precision_lab.mode(form) != precision_lab.mode(v):
                candidates.append((title, form))
    if v["compare_formats"] == "on":
        if (
            v["precision"] != "bf16"
            or not v["transformer"]
            or "bf16" not in v["transformer"].lower()
        ):
            raise ValueError("跨格式搜索需明确选择 BF16 底模和 BF16 精度。")
        for label, fmt in [
            ("BF16", "compute"),
            ("FP8 权重", "fp8"),
            ("FP8 矩阵", "fp8_compute"),
        ]:
            if fmt == v["base_precision"]:
                continue
            form = dict(
                v,
                base_precision=fmt,
                protect="off",
                int8_compute="off",
                cuda_rows="off",
                fwd_kernel="off",
                dx_kernel="off",
            )
            if fmt == "compute":
                form.update(stream_override="ring", stream_resident=str(max(2, n // 2)))
            candidates.append((label, form))
    candidates.append(
        (
            "PyTorch SDPA" if v["kernel"] == "auto" else "自动内核",
            dict(
                v,
                kernel="eager" if v["kernel"] == "auto" else "auto",
                attn_grad="off",
                attn_reuse="off",
            ),
        )
    )
    return candidates


def measured(rows, steps):
    keys = ("step_time", "tokens_per_s", "samples_per_s")
    if (
        steps < 2
        or [r.get("step") for r in rows] != list(range(1, steps + 1))
        or any(
            not finite(r.get("loss"))
            or not finite(r.get("grad_norm", 0))
            or r.get("nonfinite_steps", 0)
            or r.get("skipped_steps", 0)
            or (r["step"] > 1 and any(not finite(r.get(k)) or r[k] <= 0 for k in keys))
            for r in rows
        )
    ):
        raise ValueError("样本不足、跳步或存在非有限指标，未参与排名。")
    # Medians remain compatible with KM-TRAIN-1. Aggregate throughput
    # includes slow steps such as BF16 restoration and variable batches.
    rows = rows[1:]
    durations = sorted(r["step_time"] for r in rows)
    elapsed = math.fsum(durations)
    tokens = sum(round(r["tokens_per_s"] * r["step_time"]) for r in rows)
    samples = sum(round(r["samples_per_s"] * r["step_time"]) for r in rows)
    return dict(
        **{k: statistics.median(r[k] for r in rows) for k in keys},
        totalSec=elapsed,
        totalTokens=tokens,
        totalSamples=samples,
        overallTokensPerSec=tokens / elapsed,
        stepP95=durations[math.ceil(0.95 * len(durations)) - 1],
        steps=len(rows),
        peak=peak(rows, "vram_peak_alloc"),
        devicePeak=peak(rows, "vram_device"),
        reserved=peak(rows, "vram_peak_reserved"),
    )


def recommendations(results, capacity):
    good = [
        r
        for r in results
        if r.get("ok")
        and r.get("eligible", True)
        and r.get("devicePeak")
        and r.get("peak")
    ]
    if not good or not capacity:
        return {}
    safe = [r for r in good if r["devicePeak"] <= capacity * 0.94]
    return {
        k: item["id"]
        for k, item in {
            "eco": min(good, key=lambda r: r["devicePeak"]),
            "balanced": max(safe, key=lambda r: r["tokens_per_s"], default=None),
            "speed": max(good, key=lambda r: r["tokens_per_s"]),
        }.items()
        if item is not None
    }
