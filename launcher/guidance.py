"""Read-only training previews and evidence from a run. Never load a model or start CUDA."""

import json
import re
import stat
from pathlib import Path

from core import read, tail

GIB = 2**30
MIB = 2**20
# MossArchConfig.depth, only for runs without original weights or explicit depth.
MOSS_DEPTH = 42
PROFILES = {"balanced": 16, "low": 4, "minimal": 2}
AUTO = {"auto", "dynamic", "joint"}


def _reader():
    if Path(__file__).with_name("desktop_gpu.py").is_file():
        import desktop_gpu as reader
    else:
        from frontend import desktop_gpu as reader
    return reader


def _integer(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def split_slots(depth, mode, requested):
    """See WeightStream. Rotating slots are buffers, not extra frozen layers."""
    if not 1 <= depth <= 1024:
        return {}
    if mode == "off":
        requested = depth
    if mode not in ("off", "ring", "swap") or _integer(requested) < min(2, depth):
        return dict(depth=depth, mode=mode)
    slots = min(_integer(requested), depth)
    kept = 0 if mode == "swap" else depth if slots == depth else slots - 2
    return dict(
        depth=depth,
        mode=mode,
        slots=slots,
        kept=kept,
        rotating=slots - kept,
        outside=depth - slots,
    )


def residency(v, gpu, caption=None):
    """A configuration preview, not a measurement. The training CUDA query remains authoritative."""
    reader = _reader()
    model = reader.detect(
        v["weights"], v["transformer"], v["variant"], v["algorithm"] == "full"
    )
    if not model:
        return dict(note="选择模型根目录和 DiT 权重，即可预览各层如何使用显存。")
    total = _integer(gpu.get("total")) * MIB
    used = _integer(gpu.get("used"), -1) * MIB
    free = total - used if 0 <= used <= total and total else None
    profile = v["memory"]
    plan = v["slot_plan"]
    manual = reader.manual(v)
    mode = "ring"
    note = ""
    if plan in AUTO:
        if v["algorithm"] == "full":
            return dict(depth=model.depth, note="自动驻留只支持 LoRA 和 DoRA。")
        if not total or free is None:
            return dict(
                depth=model.depth, note="暂时无法读取可用显存，开训时重新计算。"
            )
        from layer_plan import apply_ceiling, slot_budget

        try:
            v, info = apply_ceiling(v, slot_budget(v, model, free, total))
            slots = info["n"]
        except ValueError as err:
            return dict(
                depth=model.depth,
                note=str(err)
                if not str(err).startswith("invalid literal")
                else "请检查槽位和训练参数。",
            )
        basis = "动态起点" if plan != "auto" else "自动起点"
        note = "开训时会按当时的空闲显存重新计算。"
    elif manual:
        slots = _integer(v["stream_resident"])
        if slots < 2:
            return dict(depth=model.depth, note="环形加载至少需要 2 个槽位。")
        basis = "手动设置"
        if slots > model.depth:
            note = f"模型只有 {model.depth} 层，超出的槽位不生效。"
    elif profile == "speed":
        mode, slots, basis = "off", model.depth, "全部常驻"
    elif profile in PROFILES:
        slots, basis = PROFILES[profile], "显存策略"
    else:
        return dict(
            depth=model.depth,
            basis="自动策略",
            note="由训练器在启动时选择显存策略，实际槽位将在监控里显示。",
        )
    if mode == "ring" and v["algorithm"] == "full":
        mode = "swap"
    result = split_slots(model.depth, mode, slots)
    result.update(basis=basis, note=note, model=model.name)
    if not total:
        result["note"] = "未读取到显存容量，暂不计算余量。"
        return result
    result.update(total=total / GIB, free=free / GIB if free is not None else None)
    tokens = max(1, min(_integer(caption, 512), 1000000))
    try:
        estimate = reader.memory_estimate(model, v, total, tokens)
    except (KeyError, ValueError, TypeError, ArithmeticError):
        estimate = "检查步数、Rank、组批和图像尺寸后再估算。"
    if isinstance(estimate, str):
        result["note"] = estimate
    else:
        limit, usage = estimate
        risk = (
            "over"
            if usage > total or (free is not None and usage > free)
            else "tight"
            if usage > 0.8 * total
            else "ok"
        )
        result.update(
            suggested=max(0, limit),
            usage=usage / GIB,
            risk=risk,
            caption=tokens,
            canApply=plan == "fixed"
            and 2 <= limit <= model.depth
            and mode == "ring"
            and manual
            and v["protect"] not in ("adaptive", "adaptive2"),
        )
    return result


def _existing_depth(cfg):
    try:
        if cfg.get("WEIGHTS"):
            model = _reader().detect(
                cfg["WEIGHTS"],
                cfg.get("TRANSFORMER"),
                cfg.get("VARIANT") or "base",
                cfg.get("ALGO") == "full",
            )
            if model:
                return model.depth, "权重头"
    except (OSError, LookupError, ValueError, TypeError):
        pass
    explicit = _integer((cfg.get("ARCH_OVERRIDES") or {}).get("depth"))
    return (explicit, "模型配置") if explicit else (MOSS_DEPTH, "MOSS 默认层数")


def _memory_fields(text):
    plans = re.findall(r"training memory plan:[^\n]*\n((?:[ \t]+[^\n]*\n)+)", text)
    for plan in reversed(plans):
        fields = dict(
            re.findall(r"(?m)^[ \t]+(stream|stream_resident)[ \t]+(\w+)", plan)
        )
        if "stream" in fields or "defaults hidden" in plan:
            return fields.get("stream", "off"), _integer(fields.get("stream_resident"))
    return None


def _plain_dir(path):
    info = path.lstat()
    return stat.S_ISDIR(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _revision(file):
    try:
        meta = file.lstat()
        return f"{meta.st_size}.{meta.st_mtime_ns}"
    except OSError:
        return "-"


def _files_stamp(folder):
    """A cheap hint for refreshing an open gallery as the trainer writes a round."""
    try:
        root = folder / "samples"
        if not _plain_dir(root):
            return ""
        latest = max(
            (
                p
                for p in root.glob("step_*")
                if re.fullmatch(r"step_[0-9]{1,12}", p.name)
            ),
            key=lambda p: int(p.name[5:]),
            default=None,
        )
        revision = _revision(root)
        if not latest or not _plain_dir(latest):
            return revision
        # settings, sheet and the overall grid can finish after the numbered
        # images. Overwriting grid.png need not change its directory timestamp.
        return ".".join(
            (
                revision,
                latest.name,
                _revision(latest),
                _revision(latest / "settings.json"),
                _revision(latest / "sheet.png"),
                _revision(root / "grid.png"),
            )
        )
    except OSError:
        return ""


def _checkpoint(folder):
    top = folder / "checkpoints"
    entries = (
        p
        for p in top.glob("step_*/state.json")
        if re.fullmatch(r"step_[0-9]{1,12}", p.parent.name)
    )
    for p in sorted(entries, key=lambda p: int(p.parent.name[5:]), reverse=True):
        data = read(p)
        if not isinstance(data, dict):
            continue
        n = _integer(data.get("step"))
        total = _integer(data.get("samples"))
        if n > 0 and total > 0 and n == int(p.parent.name[5:]):
            return n, total, "检查点"
    return 0, 0, ""


class RunGuide:
    """Read volume from checkpoint counters or contiguous rank windows, never rounded images/s."""

    def __init__(self, folder, cfg=None):
        self.folder = Path(folder)
        self.cfg = cfg or read(self.folder / "config.json")
        self.depth, self.depthSource = _existing_depth(self.cfg)
        self.rank = self.folder / "ranks/rank0.jsonl"
        self.position = 0
        self.signature = None
        self.start = _checkpoint(self.folder)
        self.counters = self.start
        self.images = 0
        self.memory = None
        self.logs = {}
        self.device = ""
        self.single = (
            _integer(
                read(self.folder / "ranks/summary.json").get("job", {}).get("world"), 1
            )
            == 1
        )

    def update_windows(self):
        if not self.single:
            return
        try:
            meta = self.rank.stat()
            signature = (meta.st_dev, meta.st_ino)
            if signature != self.signature or self.position > meta.st_size:
                self.position = 0
                self.signature = signature
                self.counters = self.start
            if meta.st_size <= self.position:
                return
            with self.rank.open("rb") as f:
                f.seek(self.position)
                for line in f:
                    try:
                        row = json.loads(line)
                    except (UnicodeError, ValueError):
                        if not line.endswith(b"\n"):
                            break
                        continue
                    if not isinstance(row, dict):
                        continue
                    self.position = f.tell()
                    step = _integer(row.get("step"))
                    size = _integer(row.get("steps"))
                    samples = _integer(row.get("samples"))
                    if (
                        step > 0
                        and size > 0
                        and samples > 0
                        and step - size == self.counters[0]
                    ):
                        self.counters = step, self.counters[1] + samples, "训练计数"
        except OSError:
            return

    def update_logs(self):
        for file in ("log.txt", "desktop_training.log"):
            if self.memory and self.images:
                break
            path = self.folder / file
            try:
                stamp = path.stat().st_mtime_ns
                if self.logs.get(file) == stamp:
                    continue
                with path.open("rb") as f:
                    text = f.read(1024 * 1024).decode("utf8", "replace")
                self.logs[file] = stamp
            except OSError:
                continue
            info = _memory_fields(text)
            if info:
                self.memory = info
            counts = re.findall(r"\[scan\.runner\].*?catalog:\s*(\d+) images?", text)
            if counts and len(self.cfg.get("DATASETS") or []) <= 1:
                self.images = int(counts[-1])

    def snapshot(self, runtime=None, final=False):
        self.update_logs()
        self.update_windows()
        cfg = self.cfg
        counts = self.counters
        if final:
            matches = re.findall(
                r"Return value: TrainState\(step=(\d+), tokens=\d+, samples=(\d+)",
                tail(self.folder / "desktop_training.log", 48000),
            )
            if matches and int(matches[-1][0]) > counts[0]:
                counts = int(matches[-1][0]), int(matches[-1][1]), "训练日志"
        memory = (runtime or {}).get("memory") or {}
        mode, n = self.memory or ("", None)
        source = "训练日志"
        depth = self.depth
        if _integer(memory.get("current")) >= 2:
            mode, n, source = (
                "ring",
                int(memory["current"]),
                "运行记录" if final else "实时调度",
            )
            depth = _integer(memory.get("depth")) or depth
        elif not mode:
            policy = cfg.get("MEMORY_OVERRIDES") or {}
            profile = cfg.get("MEMORY_PROFILE")
            mode = (
                policy.get("stream")
                or cfg.get("STREAM")
                or ("off" if profile == "speed" else "ring")
            )
            n = (
                policy.get("stream_resident")
                or cfg.get("STREAM_RESIDENT")
                or PROFILES.get(profile)
            )
            source = "按原配置推算"
        if mode == "ring" and cfg.get("ALGO") == "full":
            mode = "swap"
        residency = split_slots(depth, mode, n)
        residency.update(
            basis=source, depthSource=self.depthSource if not memory else "调度记录"
        )
        sampling = dict(
            every=_integer(cfg.get("SAMPLE_EVERY")),
            baseline=bool(cfg.get("SAMPLE_AT_START")),
            prompts=len(cfg.get("SAMPLE_PROMPTS") or []),
        )
        return dict(
            images=self.images,
            total=counts[1],
            measuredStep=counts[0],
            source=counts[2],
            residency=residency,
            sampling=sampling,
            stamp=_files_stamp(self.folder),
        )


def safe_snapshot(tracker, runtime=None, final=False):
    # A broken optional log must never abort training or block inspection.
    try:
        return tracker.snapshot(runtime, final)
    except (
        OSError,
        TypeError,
        ValueError,
        LookupError,
        AttributeError,
        ArithmeticError,
    ):
        return None


def tracker_for(folder, cfg=None):
    try:
        return RunGuide(folder, cfg)
    except (
        OSError,
        TypeError,
        ValueError,
        LookupError,
        AttributeError,
        ArithmeticError,
    ):
        return None
