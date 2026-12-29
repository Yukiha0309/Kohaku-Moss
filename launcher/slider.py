"""Slider job planning and dispatch. No torch imports or GPU work on preflight."""

import base64
import filecmp
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from kohakumoss.weights import TEXT, VAE, comfy_file

SIDES = ("negative", "positive")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ROOT = Path(__file__).resolve().parents[1]
FORMAT = "kohaku.moss.signed-lora.v1"
PRESETS = {
    "light": (14, ("q", "k", "v", "o")),
    "balanced": (14, ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")),
    "full": (42, ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")),
}


def clean(value, label, limit=2000, required=True):
    if not isinstance(value, str) or "\0" in value:
        raise ValueError(f"{label}应为文本。")
    value = value.strip()
    if (required and not value) or len(value) > limit:
        raise ValueError(f"请填写{label}，最多 {limit} 个字符。")
    return value


def project_name(value):
    value = clean(value, "滑块名称", 54)
    if (
        re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
        or value.endswith(".")
        or re.fullmatch(
            r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]",
            value.split(".")[0].rstrip(),
            re.I,
        )
    ):
        raise ValueError("滑块名称请使用合法的文件名，不含路径、设备名或结尾的点。")
    return value


def numeric(options, key, title, lo, hi, kind=int):
    try:
        value = kind(str(options.get(key, "")))
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError
        return value
    except (ValueError, OverflowError):
        raise ValueError(f"{title}须在 {lo} 到 {hi} 之间。") from None


def local_folder(value, title):
    p = Path(clean(value, title)).expanduser()
    if not p.is_absolute() or not p.is_dir():
        raise ValueError(f"{title}不存在，请选择现有文件夹。")
    return p.resolve()


def stamp(path):
    info = Path(path).stat()
    return info.st_size, info.st_mtime_ns


def pair_rows(source, fallback, check_stop):
    from PIL import Image

    def inspect(path):
        try:
            with Image.open(path) as im:
                if getattr(im, "n_frames", 1) > 1:
                    raise ValueError(f"{path.name} 是动图，请先选一帧。")
                w, h = im.size
                if im.getexif().get(274, 1) in {5, 6, 7, 8}:
                    w, h = h, w
                if min(w, h) < 16 or max(w, h) > 4 * min(w, h):
                    raise ValueError(
                        f"{path.name} 的短边需至少 16 像素，宽高比不超过 4 倍。"
                    )
                return w, h
        except (OSError, Image.DecompressionBombError) as e:
            raise ValueError(f"无法读取图片 {path.name} · {e}") from e

    keys = (*SIDES, "neutral")
    folders = sorted(
        d for d in source.iterdir() if d.is_dir() and not d.name.startswith(".")
    )
    if not folders:
        raise ValueError(
            "请选择配对根目录。每组各用一个子目录，例如 001/negative.png 和 001/positive.png。"
        )
    rows = []
    for d in folders:
        check_stop()
        files = {}
        dimensions = {}
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_TYPES:
                continue
            key = p.stem.lower()
            if key not in keys or key in files:
                raise ValueError(
                    f"{d.name} 有多余或重名图片 {p.name}。每个方向只保留一张。"
                )
            files[key] = str(p)
            dimensions[key] = inspect(p)
        if not files and d.name.lower() in {"thumbs", "__macosx"}:
            continue
        missing = [k for k in SIDES if k not in files]
        if missing:
            raise ValueError(f"{d.name} 缺少 {'、'.join(missing)} 图片。请检查文件名。")
        w, h = dimensions["negative"]
        if any(w * y != h * x for x, y in dimensions.values()):
            raise ValueError(f"{d.name} 各图宽高比不一致。请先对齐主体、构图及画幅。")
        if filecmp.cmp(files["negative"], files["positive"], shallow=False):
            raise ValueError(f"{d.name} 的两张端点图片完全相同，无法学习概念差异。")
        caption = d / "caption.txt"
        text = fallback
        if caption.is_file():
            try:
                if caption.stat().st_size > 8192:
                    raise ValueError(f"{d.name} 的 caption.txt 过长。")
                text = clean(
                    caption.read_text(encoding="utf-8-sig"), d.name + " 的 caption.txt"
                )
            except UnicodeDecodeError as e:
                raise ValueError(f"{d.name} 的 caption.txt 请保存为 UTF-8。") from e
        if not text:
            raise ValueError(f"{d.name} 需要 caption.txt 或页面中的共同描述。")
        rows.append(
            dict(
                files=files,
                stamps={k: stamp(p) for k, p in files.items()},
                caption=text,
                width=w,
                height=h,
                group=d.name,
            )
        )
    if not rows:
        raise ValueError("没有可训练的配对组。")
    return rows


def normalized(text):
    return " ".join(text.casefold().split())


def lines(value, label, limit=1024):
    raw = clean(value, label, 64000)
    entries = [clean(x, label) for x in raw.splitlines() if x.strip()]
    if not 1 <= len(entries) <= limit:
        raise ValueError(f"{label}需填写 1 至 {limit} 行。")
    return list(dict.fromkeys(entries))


def concept_groups(options):
    extra = options.get("groups", [])
    if not isinstance(extra, list) or len(extra) > 63:
        raise ValueError("附加描述组应为列表，最多添加 63 组。")
    groups = []
    for number, item in enumerate([options, *extra], 1):
        label = f"描述组 {number}"
        if not isinstance(item, dict):
            raise ValueError(f"{label} 的格式不正确。")
        ends = {
            k: clean(
                item.get(k, ""),
                label + (" 负端描述" if k == "negative" else " 正端描述"),
            )
            for k in SIDES
        }
        if normalized(ends["negative"]) == normalized(ends["positive"]):
            raise ValueError(f"{label} 的两端描述相同，请写出同一属性的两种表现。")
        weight = numeric(
            {"weight": item.get("weight", 1)},
            "weight",
            label + " 权重",
            0.01,
            10,
            float,
        )
        members = []
        if options["mode"] == "text" or number > 1:
            kind = "中性场景" if options["mode"] == "text" else "配对子目录名"
            members = lines(item.get("scenes", ""), label + " " + kind)
        groups.append(dict(id=number, ends=ends, weight=weight, members=members))
    return groups


def apply_concepts(rows, groups, mode):
    """Bind prompts to the actual scene, never to its position after shuffling."""

    def attach(row, group):
        for key in SIDES:
            row[key] = f"{row['caption']}, {group['ends'][key]}"
        if len(groups) > 1 or group["weight"] != 1.0:
            row.update(concept=group["id"], weight=group["weight"])

    if mode == "joint":
        folders = {row["group"].casefold() for row in rows}
        overrides = {}
        for group in groups[1:]:
            for name in group["members"]:
                key = name.casefold()
                if key not in folders:
                    raise ValueError(
                        f"描述组 {group['id']} 找不到配对子目录 {name}，请只填写子目录名。"
                    )
                if key in overrides:
                    raise ValueError(
                        f"配对子目录 {name} 被重复指定。每组图片只能使用一对描述。"
                    )
                overrides[key] = group
        for row in rows:
            attach(row, overrides.get(row["group"].casefold(), groups[0]))
        return
    seen = {}
    for group in groups:
        for caption in group["members"]:
            row = dict(caption=caption)
            attach(row, group)
            key = tuple(normalized(row[k]) for k in ("caption", *SIDES))
            if key in seen:
                if seen[key] != group["id"]:
                    raise ValueError(
                        f"描述组 {group['id']} 与第 {seen[key]} 组的场景和两端描述重复。"
                    )
                continue
            if (key[0], key[2], key[1]) in seen:
                raise ValueError(
                    f"描述组 {group['id']} 中同一场景的正负描述与另一组颠倒。"
                )
            seen[key] = group["id"]
            rows.append(row)
            if len(rows) > 1024:
                raise ValueError("所有描述组共计最多 1024 条中性场景。")


def protection(options, rows, groups):
    enabled = options.get("anchorEnabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("请选择是否启用锚点保护。")
    if not enabled:
        return [], 0.0
    prompts = lines(options.get("anchors", ""), "锚点保护场景", 256)
    avoid = {
        normalized(row[k]) for row in rows for k in ("caption", *SIDES) if k in row
    }
    avoid.update(normalized(x) for group in groups for x in group["ends"].values())
    distinct = {}
    for index, prompt in enumerate(prompts, 1):
        key = normalized(prompt)
        if key in avoid:
            raise ValueError(
                f"锚点第 {index} 条和训练内容相同。请写希望滑块不改变的其他场景。"
            )
        distinct.setdefault(key, prompt)
    weight = numeric(
        {"anchorWeight": options.get("anchorWeight", 0.25)},
        "anchorWeight",
        "锚点保护权重",
        0.01,
        2,
        float,
    )
    return list(distinct.values()), weight


def projections(preset):
    count, names = PRESETS[preset]
    layers = range(1, 42, 3) if count == 14 else range(42)
    return [f"layers.{i}.proj.{name}" for i in layers for name in names]


def backbone_info(path, preset, rank):
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="np") as model:
            keys = set(model.keys())
            types = set()
            sizes = {
                "qkv": [9216, 3072],
                "o": [3072, 3072],
                "ffn_up_gate": [16384, 3072],
                "ffn_down": [3072, 8192],
            }
            for i in range(42):
                for key, shape in sizes.items():
                    name = f"layers.{i}.proj.{key}.weight"
                    if name not in keys or model.get_slice(name).get_shape() != shape:
                        raise ValueError("需要 ComfyUI 格式的 42 层 MOSS-Image DiT。")
                    types.add(model.get_slice(name).get_dtype())
            if (
                len(types) != 1
                or not types <= {"BF16", "I8"}
                or "layers.42.proj.o.weight" in keys
            ):
                raise ValueError("请选择原始 BF16 或 INT8 ConvRot MOSS 底模。")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"无法读取底模的 safetensors 文件头 · {e}") from e
    widths = {
        "q": 6144,
        "k": 6144,
        "v": 6144,
        "o": 6144,
        "ffn_up_gate": 19456,
        "ffn_down": 11264,
    }
    params = rank * sum(widths[x.rsplit(".", 1)[1]] for x in projections(preset))
    return ("INT8" if types.pop() == "I8" else "BF16"), params


def make_plan(v, options, check_stop=lambda: None):
    if not isinstance(options, dict):
        raise ValueError("滑块配置格式错误。")
    name = project_name(options.get("name", ""))
    mode = options.get("mode")
    preset = options.get("preset", "balanced")
    if (
        mode not in ("text", "pairs", "joint")
        or not isinstance(preset, str)
        or preset not in PRESETS
    ):
        raise ValueError("请选择文本引导、配对图片或图文联合，以及有效的训练层范围。")
    labels = {
        k: clean(
            options.get(k + "Label", ""),
            "负端名称" if k == "negative" else "正端名称",
            50,
        )
        for k in SIDES
    }
    if normalized(labels["negative"]) == normalized(labels["positive"]):
        raise ValueError("两端请使用不同的名称，以免加载时混淆。")
    steps = numeric(options, "steps", "训练步数", 1, 100000)
    rank = numeric(options, "rank", "Rank", 1, 64)
    lr = numeric(options, "lr", "学习率", 1e-7, 0.005, float)
    seed = numeric(options, "seed", "随机种子", 0, 2**32 - 1)
    size = numeric(options, "size", "训练分辨率", 256, 1024)
    if size % 32:
        raise ValueError("分辨率需为 32 的倍数。")
    # Old WebViews requested two independent adapters. Never silently train a different objective.
    if "split" in options:
        raise ValueError("滑块训练已改为单个标准 LoRA。请重新打开启动器检查方向。")
    groups = concept_groups(options) if mode != "pairs" else []
    rows = []
    if mode != "text":
        pair_dir = local_folder(options.get("source", ""), "配对图片根目录")
        fallback = clean(options.get("fallback", ""), "共同描述", required=False)
        rows = pair_rows(pair_dir, fallback, check_stop)
    if groups:
        apply_concepts(rows, groups, mode)
    anchors, anchor_weight = protection(options, rows, groups)
    if steps < len(anchors):
        raise ValueError(
            f"填写了 {len(anchors)} 条锚点保护场景，训练步数至少设为 {len(anchors)}。"
        )
    trajectory = 0
    if mode == "text" or anchors:
        trajectory = numeric(
            {"trajectory": options.get("trajectory", 8)},
            "trajectory",
            "轨迹步数",
            3,
            32,
        )
    text_percent = 100 if mode == "text" else 0
    if mode == "joint":
        text_percent = numeric(
            {"textPercent": options.get("textPercent", 50)},
            "textPercent",
            "文字占比（%）",
            1,
            99,
        )
    if steps < len(rows):
        raise ValueError(
            f"有 {len(rows)} 组素材，训练步数至少设为 {len(rows)}，保证每组都能参与训练。"
        )
    if steps < 2 * len(rows) and any("neutral" in row.get("files", {}) for row in rows):
        raise ValueError(
            f"含中性图时至少设为 {2 * len(rows)} 步，保证完整训练一轮端点和一轮位移。"
        )
    root = local_folder(v["weights"], "权重根目录")
    filename = v["transformer"]
    if (
        not filename
        or Path(filename).name != filename
        or not filename.lower().endswith(".safetensors")
    ):
        raise ValueError("请明确选择 MOSS 底模文件。")
    model = root / "diffusion_models" / filename
    if not model.is_file():
        raise ValueError("权重目录的 diffusion_models 中找不到所选底模。")
    precision, params = backbone_info(model, preset, rank)
    try:
        encoder = comfy_file(root, TEXT)
        vae = comfy_file(root, VAE) if mode != "text" else None
    except FileNotFoundError as e:
        raise ValueError(
            f"权重目录缺少所需的 Qwen 文本编码器或 FLUX.2 VAE · {e}"
        ) from e
    dest = (
        local_folder(v["output"], "输出目录") if v["output"] else ROOT / "runs"
    ) / "sliders"
    if dest.is_symlink() or getattr(dest, "is_junction", lambda: False)():
        raise ValueError("请使用普通的 sliders 输出目录。")
    target = dest / name
    if target.exists() or target.is_symlink():
        raise ValueError(f"滑块 {name} 已存在，请换一个名称。已有文件不会覆盖。")
    if mode != "text" and target.is_relative_to(pair_dir):
        raise ValueError("请将输出目录和配对素材根目录分开。")
    if os.name == "nt" and len(str(target / (name + ".safetensors"))) > 248:
        raise ValueError("完整输出路径过长，请缩短滑块名称或输出路径。")
    required = params * 2 + 2 * 1024**2
    if dest.parent.exists() and shutil.disk_usage(dest.parent).free < required:
        raise ValueError("输出盘可用容量不足，请换一个目录。")
    return dict(
        name=name,
        labels=labels,
        mode=mode,
        preset=preset,
        steps=steps,
        rank=rank,
        lr=lr,
        seed=seed,
        size=size,
        format=FORMAT,
        trajectory=trajectory,
        text_percent=text_percent,
        anchors=anchors,
        anchor_weight=anchor_weight,
        rows=rows,
        model=str(model),
        encoder=str(encoder),
        vae=str(vae or ""),
        weights_info=[stamp(p) for p in (model, encoder, vae) if p],
        precision=precision,
        params=params,
        target=str(target),
        gpu=numeric(v, "gpu_index", "显卡编号", 0, 1023),
    )


def training_signature(plan):
    # Staging is unique per attempt. Resume itself is not a training setting.
    stable = {k: v for k, v in plan.items() if k not in ("staging", "resume_required")}
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def describe(plan):
    total = len(plan["rows"])
    neutral = sum("neutral" in row.get("files", {}) for row in plan["rows"])
    return dict(
        type="sliderPlan",
        name=plan["name"],
        mode=plan["mode"],
        total=total,
        labels=plan["labels"],
        neutral=neutral,
        groups=len({r.get("concept", 1) for r in plan["rows"]})
        if plan["mode"] != "pairs"
        else 0,
        anchors=len(plan["anchors"]),
        anchorWeight=plan["anchor_weight"],
        textPercent=plan["text_percent"],
        trajectory=plan["trajectory"],
        model=Path(plan["model"]).name,
        encoder=Path(plan["encoder"]).name,
        vae=Path(plan["vae"]).name,
        steps=plan["steps"],
        params=plan["params"],
        format=plan["format"],
        filename=plan["name"] + ".safetensors",
        target=plan["target"],
        precision=plan["precision"],
        gpu=plan["gpu"],
        mib=round(plan["params"] * 2 / 2**20, 1),
        signature=training_signature(plan),
    )


def preview(plan):
    """Show real examples only during preflight. Keep result/history prompt-free."""

    def sample(row):
        return {k: row[k] for k in ("caption", *SIDES, "group") if k in row}

    row = plan["rows"][0]
    result = sample(row)
    if plan["anchors"]:
        result["anchor"] = plan["anchors"][0]
    if any("concept" in r for r in plan["rows"]):
        summary = {}
        for r in plan["rows"]:
            key = r["concept"]
            if key not in summary:
                summary[key] = dict(id=key, count=0, weight=r["weight"], **sample(r))
            summary[key]["count"] += 1
        result["groups"] = [summary[k] for k in sorted(summary)]
    if plan["mode"] == "text":
        return result
    from PIL import Image, ImageOps

    thumbs = {}
    for key, path in row["files"].items():
        try:
            with Image.open(path) as raw:
                img = ImageOps.exif_transpose(raw)
                img.thumbnail((280, 180), Image.Resampling.LANCZOS)
                out = io.BytesIO()
                img.convert("RGB").save(out, format="JPEG", quality=84)
                thumbs[key] = base64.b64encode(out.getvalue()).decode("ascii")
        except OSError as exc:
            raise ValueError(f"第一组的 {key} 图片无法解码，请检查素材。") from exc
    return {**result, "images": thumbs}


def dispatch(req, v, folder, run_stage, check_stop):
    plan = make_plan(v, req["slider"], check_stop)
    result = describe(plan)
    if req["action"] == "validate":
        return {**result, "example": preview(plan)}
    if req["action"] != "train" or req.get("confirmed") != result["signature"]:
        raise ValueError("滑块配置或配对清单已变化，请重新检查方案并确认。")
    dest = Path(plan["target"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("slider_train.py")
    with tempfile.TemporaryDirectory(
        prefix=".km-", dir=dest.parent, ignore_cleanup_errors=True
    ) as stage:
        # Only the verified standard adapter is published. Job inputs stay private.
        plan["staging"] = stage
        if "resumeId" in req:
            plan["resume_required"] = True
        config = folder / "slider-job.json"
        config.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        cmd = [sys.executable, "-B", "-u", str(script), str(config)]
        with tempfile.TemporaryDirectory(
            dir=folder, ignore_cleanup_errors=True
        ) as cache:
            run_stage([*cmd, "encode", cache], folder, "slider_encode", "编码滑块素材")
            check_stop()
            run_stage([*cmd, "train", cache], folder, "train", "训练概念滑块 LoRA")
        artifact = Path(stage) / result["filename"]
        if (
            list(Path(stage).iterdir()) != [artifact]
            or artifact.is_symlink()
            or not artifact.is_file()
            or not artifact.stat().st_size
        ):
            raise ValueError("滑块训练没有生成预期的单个 LoRA 文件。")
        check_stop()
        if dest.exists():
            raise ValueError("训练期间出现了同名文件夹，已中止发布。")
        Path(stage).rename(dest)
    return {
        **result,
        "type": "sliderTrain",
        "files": {"lora": result["filename"]},
        "log": str(folder),
    }
