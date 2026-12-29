"""Desktop presets and shared training/cache configuration fields."""

from pathlib import Path
from importlib import util as importlib_util
import json
import re

if __package__:
    from .desktop_sample_config import DEFAULT_ROWS, prompt_rows, sample_config
else:
    from desktop_sample_config import DEFAULT_ROWS, prompt_rows, sample_config


def _has(module: str) -> bool:
    """True when an optional optimiser dependency is importable."""
    try:
        return importlib_util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


# Built-in optimisers need no extra package; prodigy / schedule_free do.
OPTIMIZERS = ["adamw", "adamw16", "adamw8bit", "adamw8bit_kernel", "muon"]
if _has("prodigyopt"):
    OPTIMIZERS.append("prodigy")
if _has("schedulefree"):
    OPTIMIZERS.append("schedule_free")
OPTIMIZER_REQUIREMENTS = {"prodigy": "prodigyopt", "schedule_free": "schedulefree"}

FIXED_8GB = {
    "steps": "1200", "dim": "32", "alpha": "32", "lr": "0.0002",
    "optimizer": "adamw",
    "resolution": "1024", "target_area": "1048576", "batch_size": "4",
    "precision": "bf16", "algorithm": "lora", "variant": "base",
    "memory": "balanced", "cache": "offline", "caption": "mix_nl",
    "txt_as": "tags", "batching": "tokens", "max_tokens": "5000",
    "base_precision": "int8", "stream_override": "balanced_ring",
    "stream_resident": "8", "save_every": "200", "keep_last": "0",
    "schedule": "constant", "warmup": "auto", "seed": "0",
    "cache_action": "build", "cache_dir": "", "caption_variants": "4",
    "text_dtype": "bf16", "text_precision": "int8", "quant_group": "0",
    "text_memory": "auto", "text_ahead": "8", "vae_dtype": "bf16",
    "latent_batch": "1", "text_batch": "32", "gpu_index": "0",
    "tune": "table", "log_every": "10", "sample_every": "0",
    "sample_prompt": "a lighthouse on a rocky coast at sunset",
    "sample_prompts": DEFAULT_ROWS, "sample_width": "1024", "sample_height": "1024",
    "sample_steps": "20", "sample_cfg": "3.0", "sample_negative": "",
    "train_text_refiner": "False", "overlong": "drop_tokens",
    "transformer": "",
}

TARGET_AREA_SIDES = (512, 640, 768, 896, 1024, 1152, 1280, 1536)


def target_area_choices(current: str) -> tuple[list[str], str, dict[str, str]]:
    """Return readable area choices while keeping the form value numeric."""
    choices = [("跟随分辨率", "")]
    choices.extend((f"{side} × {side}（{side * side:,} 像素）", str(side * side))
                   for side in TARGET_AREA_SIDES)
    mapping = {label: value for label, value in choices}
    current = str(current or "").strip()
    selected = next((label for label, value in choices if value == current), None)
    if selected is None:
        selected = f"当前自定义值：{current}"
        choices.insert(1, (selected, current))
        mapping[selected] = current
    return [label for label, _ in choices], selected, mapping


def variant_from_transformer_name(filename: str) -> str | None:
    """Infer a model variant only when its filename has one unambiguous token."""
    name = str(filename or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    tokens = set(re.split(r"[^a-z0-9]+", name))
    matches = tokens.intersection({"base", "sft"})
    return next(iter(matches)) if len(matches) == 1 else None

ADVANCED = [
    ("组批方式", "batching", ["tokens", "count"]),
    ("Token 预算", "max_tokens", None),
    ("目标面积（像素）", "target_area", None),
    ("基础模型精度", "base_precision", ["auto", "compute", "int8", "fp8", "fp8_compute", "mxfp8"]),
    ("流式加载覆盖", "stream_override", ["balanced_ring", "none", "ring"]),
    ("GPU 驻留块数", "stream_resident", None),
    ("训练优化器", "optimizer", OPTIMIZERS),
    ("学习率策略", "schedule", ["constant", "cosine"]),
    ("预热步数 / auto", "warmup", None),
    ("每 N 步保存 / 0 关闭", "save_every", None),
    ("保留检查点 / 0 全部", "keep_last", None),
    ("随机种子", "seed", None),
    ("缓存执行", "cache_action", ["build", "skip"]),
    ("TXT 读取方式", "txt_as", ["tags", "nl"]),
    ("标注缓存变体数", "caption_variants", None),
    ("文本计算精度", "text_dtype", ["bf16", "fp16", "auto"]),
    ("文本权重量化", "text_precision", ["int8", "auto", "compute", "fp8"]),
    ("文本量化分组", "quant_group", ["0", "64", "128"]),
    ("训练时文本驻留", "text_memory", ["auto", "ring", "offload", "resident"]),
    ("文本预取批数", "text_ahead", None),
    ("VAE 计算精度", "vae_dtype", ["bf16", "fp16", "fp32", "auto"]),
    ("图像缓存编码 Batch", "latent_batch", None),
    ("文本缓存编码 Batch", "text_batch", None),
    ("NVIDIA GPU 编号", "gpu_index", None),
    ("内核调优", "tune", ["table", "off"]),
    ("日志记录间隔", "log_every", None),
    ("训练文本精炼层", "train_text_refiner", ["False", "True"]),
    ("超长样本处理", "overlong", ["drop_tokens", "drop", "truncate_text"]),
]


def normalized(values: dict) -> dict:
    result = {**FIXED_8GB, **values}
    if result["batching"] == "tokens":
        # An unfinished count entry must not block a token-mode run.
        try:
            integer(result, "batch_size", 1)
        except ValueError:
            result["batch_size"] = FIXED_8GB["batch_size"]
    if "sample_prompts" not in values and "sample_prompt" in values:
        result["sample_prompts"] = json.dumps(prompt_rows(values), ensure_ascii=False)
    return result


def integer(values: dict, key: str, minimum: int = 0) -> int:
    try:
        number = int(values[key])
    except (TypeError, ValueError):
        raise ValueError(f"{key} 必须是整数。") from None
    if number < minimum:
        raise ValueError(f"{key} 必须大于或等于 {minimum}。")
    return number


def token_budget(values: dict) -> int:
    try:
        return integer(values, "max_tokens", 2)
    except ValueError:
        raise ValueError("Token 预算须为 ≥ 2 的整数。填 0 无效，固定每步张数请选择 count。") from None


def apply_advanced(config: dict, values: dict, root: Path) -> None:
    for label, key, options in ADVANCED:
        if options and values[key] not in options:
            raise ValueError(f"{label} 选项无效。")
    if values["cache_action"] == "build" and values["cache"] != "offline":
        raise ValueError("先构建缓存需要缓存模式为 offline；online 模式请将缓存执行设为 skip。")
    if config["ALGO"] == "full" and values["base_precision"] != "compute":
        raise ValueError("全量微调请将基础模型精度设为 compute。")
    txt_as = values["txt_as"]
    config["DATASETS"][0]["txt_as"] = txt_as
    if values["caption"] == "mix_nl":
        config["CAPTION"] = {"template": "mix", "p_nl": 1.0,
                             "nl": {"template": "nl", "keep": []},
                             "tags": {"template": "tags", "keep": [], "shuffle": True, "tag_dropout": 0.0}}
    elif values["caption"] == "nl":
        config["CAPTION"] = {"template": "nl"}
    else:
        config["CAPTION"] = {"template": "tags", "keep": [], "shuffle": True, "tag_dropout": 0.0}
    area = integer(values, "target_area", 256) if values["target_area"].strip() else config["TARGET_AREA"]
    warmup = min(config["STEPS"] - 1, 20, max(1, round(config["STEPS"] / 10))) if values["warmup"] == "auto" else integer(values, "warmup")
    if warmup >= config["STEPS"]:
        raise ValueError("预热步数必须小于训练总步数。")
    cache_dir = Path(values["cache_dir"]).expanduser() if values["cache_dir"].strip() else Path(config["DATASETS"][0]["path"]) / "cache"
    if not cache_dir.is_absolute():
        cache_dir = root / cache_dir
    integer(values, "gpu_index")
    integer(values, "latent_batch", 1)
    integer(values, "text_batch", 1)
    optimizer = (values.get("optimizer") or "adamw").strip() or "adamw"
    if optimizer not in OPTIMIZERS:
        missing = OPTIMIZER_REQUIREMENTS.get(optimizer)
        raise ValueError(
            f"优化器 {optimizer} 不可用" + (f"：需要先安装 {missing}" if missing else "，名称可能有误")
        )
    config.update(
        TARGET_AREA=area, BATCHING=values["batching"], MAX_TOKENS=token_budget(values),
        BASE_PRECISION=values["base_precision"], PRESET="attn-mlp",
        ALGO_KWARGS={"use_tucker": False, "use_scalar": False, "rank_dropout_scale": False},
        SCHEDULE={"mode": values["schedule"], "warmup": warmup, "end": -1},
        SAVE_EVERY=integer(values, "save_every"), KEEP_LAST=integer(values, "keep_last"),
        SEED=integer(values, "seed"), CACHE_DIR=str(cache_dir.resolve()), CACHE_DTYPE="bf16",
        CAPTION_VARIANTS=integer(values, "caption_variants", 1),
        TEXT_ENCODE={"memory": values["text_memory"], "ahead": integer(values, "text_ahead", 1),
                     "dtype": values["text_dtype"], "precision": values["text_precision"], "quant_group": int(values["quant_group"])},
        VAE_DTYPE=values["vae_dtype"], VAE_ENCODE={},
        RESOLUTION_MODE="resize", SIZE_STEP=16, ASPECT_RANGE=(0.25, 4.0), UPSCALE="never",
        CROP="center", FLIP=False, LATENT_ENCODER_ID="flux2-vae", TEXT_ENCODER_ID="qwen3.5-9b",
        BACKGROUND="white", RESAMPLE="lanczos", LATENT_DRAW="mode", OVERLONG=values["overlong"],
        TRAIN_TEXT_REFINER=values["train_text_refiner"] == "True", SAMPLE_EVERY=integer(values, "sample_every"),
        TUNE=values["tune"], LOG_EVERY=integer(values, "log_every", 1), METRICS_EVERY=integer(values, "log_every", 1),
        FP8_RECIPE="row", FP8_DGRAD="16bit", OPTIMIZER=optimizer,
        SAMPLE_PROMPTS=[values["sample_prompt"]] if values["sample_prompt"].strip() else [],
    )
    config["MEMORY_OVERRIDES"] = {}
    if values["stream_override"] == "ring" or (values["stream_override"] == "balanced_ring" and values["memory"] == "balanced"):
        config["MEMORY_OVERRIDES"] = {"stream": "ring", "stream_resident": integer(values, "stream_resident", 2)}
    config.update(sample_config(values))


def cache_configs(config: dict, values: dict) -> tuple[dict, dict]:
    shared = {key: config[key] for key in ("DATASETS", "CACHE_DIR", "CACHE_DTYPE", "SEED")}
    latent_keys = ("RESOLUTION_MODE", "TARGET_AREA", "SIZE_STEP", "ASPECT_RANGE", "UPSCALE", "CROP",
                   "MAX_TOKENS", "FLIP", "LATENT_ENCODER_ID", "BACKGROUND", "RESAMPLE", "LATENT_DRAW", "VAE_DTYPE")
    latent = {**shared, **{key: config[key] for key in latent_keys},
              "IMAGE_ENCODER": "kohakumoss.encoders.vae_encoder",
              "IMAGE_ENCODER_KWARGS": {"path": config["WEIGHTS"], "device": "cuda"},
              "ENCODE_BATCH": integer(values, "latent_batch", 1)}
    text = {**shared, **{key: config[key] for key in ("CAPTION", "CAPTION_VARIANTS", "TEXT_ENCODER_ID")},
            "TEXT_ENCODE": {key: config["TEXT_ENCODE"][key] for key in ("dtype", "precision", "quant_group")},
            "TEXT_ENCODER": "kohakumoss.encoders.text_encoder",
            "TEXT_ENCODER_KWARGS": {"path": config["WEIGHTS"], "device": "cuda"},
            "ENCODE_BATCH": integer(values, "text_batch", 1)}
    return latent, text
