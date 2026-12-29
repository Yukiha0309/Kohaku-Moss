"""Follow a user-selected desktop run with only the private Python standard library."""

import json
import os
import re
import stat
import time
from pathlib import Path

from training_eta import TrainingETA

LIVE = {"running", "starting", "stopping"}
FINISHED = {"completed", "failed", "cancelled", "paused"}
SELECT = "请选择具体任务的输出目录，里面应有 config.json 和训练状态或指标文件。"
FIELDS = {
    "step", "loss", "step_time", "tokens_per_s", "lr", "skipped", "time",
    "vram_device", "vram_peak_alloc", "vram_peak_reserved", "vram_allocated",
    "vram_cached", "vram_fragmented", "vram_context", "vram_other", "vram_non_torch",
}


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


def _file(path):
    """Do not follow an old task's links to logs or files outside the selected run."""
    try:
        entry = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(entry.st_mode) or (
        getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("训练记录必须是本机普通文件。")
    return entry


def _object(file, limit):
    entry = _file(file)
    if entry is None:
        return {}
    if entry.st_size <= limit:
        try:
            with file.open("rb") as f:
                data = json.loads(f.read(limit + 1))
            if isinstance(data, dict):
                return data
        except (ValueError, RecursionError):
            pass
    raise ValueError(f"{file.name} 正在写入或格式异常，请稍后重试。")


def validate(path):
    if not isinstance(path, str) or not path or path.startswith(("\\\\", "//")):
        raise ValueError(SELECT)
    folder = Path(path)
    if not folder.is_absolute() or ".." in folder.parts or not folder.is_dir():
        raise ValueError(SELECT)
    if os.name == "nt" and not re.fullmatch(r"[A-Za-z]:", folder.drive):
        raise ValueError(SELECT)
    if not _plain_dir(folder) or folder.resolve(strict=True) != folder:
        raise ValueError("请选择本机实际任务目录，不能通过链接访问。")
    cfg = _object(folder / "config.json", 4 * 1024**2)
    total = cfg.get("STEPS")
    if type(total) is not int or not 0 < total < 2**53:
        raise ValueError(SELECT)
    if not any(_file(folder / name) for name in ("desktop_status.json", "metrics.jsonl")):
        raise ValueError(SELECT)
    return folder, cfg


def _tail(path, limit):
    if not _file(path):
        return ""
    with path.open("rb") as f:
        offset = max(0, f.seek(0, 2) - limit)
        f.seek(offset)
        data = f.read(limit)
    if offset and path.suffix == ".jsonl":
        data = data.partition(b"\n")[2]
    return data.decode("utf-8-sig", "replace")


def _recent(folder):
    # Limit work per refresh even when following a multi-day run.
    rows = []
    for line in _tail(folder / "metrics.jsonl", 2 * 1024**2).splitlines()[-801:]:
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            continue  # the writer may have flushed only half of the last line
        if not isinstance(row, dict) or type(row.get("step")) is not int:
            continue
        if not 0 <= row["step"] < 2**53:
            continue
        rows.append(
            {
                k: v
                for k, v in row.items()
                if k in FIELDS and type(v) in (int, float) and abs(v) < 1e100
            }
        )
    return rows[-800:]


def snapshot(path, now=None):
    folder, cfg = validate(path)
    status = _object(folder / "desktop_status.json", 65536)
    state = status.get("state")
    if not isinstance(state, str) or state not in LIVE | FINISHED:
        state = "unknown"
    stage = status.get("stage")
    if stage not in ("validate", "cache_latents", "cache_text", "train", "export"):
        stage = ""
    sources = ("desktop_status.json", "metrics.jsonl", "desktop_training.log", "log.txt")
    stamp = max(
        (info.st_mtime for name in sources if (info := _file(folder / name))),
        default=0,
    )
    rows = _recent(folder)
    last = rows[-1] if rows else {}
    step, steps = last.get("step", 0), cfg["STEPS"]
    now = time.time() if now is None else now
    follow = state in LIVE or (state == "unknown" and step < steps)
    stale = follow and now - stamp > 120
    prompts = cfg.get("SAMPLE_PROMPTS")
    every = cfg.get("SAMPLE_EVERY")
    every = every if type(every) is int and 0 < every < 2**53 else 0
    eta = None
    if state == "running" and stage == "train" and not stale and len(rows) > 1:
        meter = TrainingETA(folder, {"STEPS": steps, "SAMPLE_EVERY": every}, started=0)
        for row in rows[-12:]:
            eta = meter.safe(row)
    # Return only selected status/metric fields. No control token, PID, raw
    # settings or command is needed to view progress.
    return dict(
        external=True, act="train", path=str(folder), name=folder.name,
        state=state, stage=stage, updated=stamp, follow=follow, stale=stale,
        step=step, steps=steps, last=last, eta=eta,
        curve=[[r["step"], r.get("loss"), r.get("tokens_per_s"), r.get("vram_device")]
               for r in rows],
        peak=max((r["vram_peak_alloc"] for r in rows if "vram_peak_alloc" in r), default=None),
        reserved=max((r["vram_peak_reserved"] for r in rows if "vram_peak_reserved" in r), default=None),
        devicePeak=max((r["vram_device"] for r in rows if "vram_device" in r), default=None),
        log=_tail(folder / "desktop_training.log", 10000) or _tail(folder / "log.txt", 10000),
        guide=dict(
            stamp=_files_stamp(folder),
            sampling=dict(every=every, baseline=bool(cfg.get("SAMPLE_AT_START")),
                          prompts=len(prompts) if isinstance(prompts, list) else 0),
        ),
    )
