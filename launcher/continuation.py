"""Durable desktop pause tickets. No stored command line is ever executed."""

import hashlib
import json
import os
import re
import time
from pathlib import Path

from core import backend, read, write

TICKET = "continuation.json"
ID = re.compile(r"\d{8}-\d{6}-[a-f0-9]{8}")
VARIABLES = ("KM_PAUSE_FILE", "KM_PAUSE_RESULT", "KM_RESUME_FILE")


class Paused(Exception):
    """The process exited cleanly after committing a complete checkpoint."""


def job_folder(state, value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("暂停记录编号无效。")
    folder = state / value
    if not folder.is_dir() or folder.resolve().parent != state.resolve():
        raise ValueError("找不到暂停记录。")
    return folder


def public(folder, data):
    return dict(
        id=folder.name,
        kind=data["kind"],
        name=data["name"],
        path=data["path"],
        step=data["step"],
        steps=data["steps"],
        updated=data["updated"],
        gpu=data["gpu"],
    )


def lookup(folder):
    data = read(folder / TICKET)
    if (
        data.get("version") != 1
        or data.get("state") != "paused"
        or data.get("kind") not in ("train", "slider")
        or not all(
            isinstance(data.get(k), str) and data[k]
            for k in ("name", "path", "requestHash", "checkpoint", "checkpointHash")
        )
        or type(data.get("updated")) not in (int, float)
        or type(data.get("gpu")) is not int
        or (data["kind"] == "train" and not isinstance(data.get("inputs"), str))
        or type(data.get("step")) is not int
        or type(data.get("steps")) is not int
        or not 0 < data["step"] < data["steps"]
        or not isinstance(data.get("request"), dict)
        or not isinstance(data["request"].get("form"), dict)
    ):
        raise ValueError("任务已结束或暂停记录不完整，请刷新列表。")
    return data


def list_paused(state):
    items = []
    for path in state.glob("*/" + TICKET):
        try:
            folder = job_folder(state, path.parent.name)
            items.append(public(folder, lookup(folder)))
        except (OSError, KeyError, ValueError, TypeError):
            continue
    return sorted(items, key=lambda x: x["updated"], reverse=True)


def _signature(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _file_stamp(p):
    value = p.stat()
    return (str(p), value.st_size, value.st_mtime_ns)


def _run_files(target):
    """Detect modified configs, input captions, images and weight replacements."""
    # The upstream entry point rewrites config.json with expanded defaults and
    # the current RESUME path. The executable plan never changes across starts.
    files = ("config.py", "desktop_pipeline.json", "layer_plan.json", "ranks.toml")
    signatures = {
        name: hashlib.sha256((target / name).read_bytes()).hexdigest()
        for name in files
        if (target / name).is_file()
    }
    cfg = read(target / "config.json")
    if "config.py" not in signatures or not cfg.get("DATASETS"):
        raise ValueError("原任务的配置文件不完整。")
    inputs = []
    ignored = {target}
    if cfg.get("CACHE_DIR"):
        ignored.add(Path(cfg["CACHE_DIR"]).resolve())
    for source in cfg["DATASETS"]:
        base = Path(source["path"]).resolve()
        if not base.is_dir():
            raise ValueError("原训练图集目录不存在，恢复路径后再继续。")
        for parent, dirs, names in os.walk(base):
            dirs[:] = sorted(
                d
                for d in dirs
                if d not in {"cache", ".kohaku2", "__pycache__"}
                and (Path(parent) / d).resolve() not in ignored
            )
            for name in sorted(names):
                p = Path(parent) / name
                if p.suffix.lower() in {
                    ".txt",
                    ".caption",
                    ".json",
                    ".webp",
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".bmp",
                    ".avif",
                    ".tif",
                    ".tiff",
                    ".jxl",
                    ".gif",
                }:
                    inputs.append(_file_stamp(p))
    root = Path(cfg["WEIGHTS"])
    from kohakumoss.weights import TEXT, VAE, comfy_file

    for component in (TEXT, VAE):
        try:
            inputs.append(_file_stamp(comfy_file(root, component)))
        except FileNotFoundError:
            inputs.append((component, None))
    name = cfg.get("TRANSFORMER")
    if name:
        inputs.append(_file_stamp(root / "diffusion_models" / name))
    else:
        for file in sorted((root / "diffusion_models").glob("*.safetensors")):
            inputs.append(_file_stamp(file))
    return _signature([signatures, inputs])


def _checkpoint_stamp(path, target, kind):
    root = target / "checkpoints"
    if (
        not path.is_absolute()
        or not path.exists()
        or path.is_symlink()
        or root.resolve() != target / "checkpoints"
        or path.resolve().parent != root
    ):
        raise ValueError("找不到原任务的暂停文件。请恢复原目录后再试。")
    if kind == "slider":
        if not path.is_file() or path.suffix != ".safetensors":
            raise ValueError("滑块暂停文件无效。")
        return _signature(_file_stamp(path))
    if not path.is_dir() or not re.fullmatch(r"step_\d{8}", path.name):
        raise ValueError("普通训练检查点无效。")
    files = [p for p in sorted(path.iterdir()) if p.is_file()]
    if not files or any(p.is_symlink() for p in files):
        raise ValueError("普通训练检查点不完整。")
    return _signature([_file_stamp(p) for p in files])


def _target(folder, data):
    if data["kind"] == "slider":
        return folder.resolve()
    target = Path(data["path"]).resolve()
    cfg = read(target / "config.json")
    if (
        target.name != data["name"]
        or cfg.get("RUN_NAME") != target.name
        or Path(cfg.get("OUTPUT_DIR", "")).resolve() != target.parent
        or cfg.get("STEPS") != data["steps"]
    ):
        raise ValueError("暂停任务的输出位置或训练计划已变化。")
    return target


def close_ticket(folder, data, status):
    data = dict(data, state=status)
    if data["kind"] == "train":
        target = _target(folder, data)
        write(
            target / backend.STATUS_FILE,
            dict(
                state=status,
                stage="train",
                exit_code=0 if status == "completed" else 130,
            ),
        )
    write(folder / TICKET, data)


def forget(folder):
    data = lookup(folder)
    # Keep the checkpoint itself, even if the output drive was disconnected.
    try:
        target = _target(folder, data)
    except (OSError, ValueError):
        target = None
    if target and data["kind"] == "train":
        status = target / backend.STATUS_FILE
        if read(status).get("state") == "paused":
            write(status, dict(state="cancelled", stage="train"))
    write(folder / TICKET, dict(data, state="cancelled"))
    return True


class Session:
    def __init__(self, folder, request, flag, saved=None):
        self.folder = folder
        self.flag = flag
        self.marker = folder / ("marker-" + flag.stem + ".json")
        self.saved = saved
        self.request = {
            k: request[k] for k in ("form", "slider", "confirmed") if k in request
        }
        self.kind = "slider" if "slider" in request else "train"
        self.target = _target(folder, saved) if saved else None
        self.stamp = None

    def validate(self):
        d = self.saved
        if self.kind != d["kind"] or d["requestHash"] != _signature(self.request):
            raise ValueError("原始训练参数已改变，无法自动继续。")
        if self.kind == "train" and _run_files(self.target) != d["inputs"]:
            raise ValueError("配置、图集或模型文件已变化，请恢复原文件后再继续。")
        if d["checkpointHash"] != _checkpoint_stamp(
            Path(d["checkpoint"]), self.target, self.kind
        ):
            raise ValueError("检查点被修改，请恢复原文件后再继续。")

    def prepare(self, directory, env):
        self.target = directory.resolve()
        if self.kind == "train":
            self.stamp = _run_files(self.target)
        env.update(KM_PAUSE_FILE=str(self.flag), KM_PAUSE_RESULT=str(self.marker))
        if self.saved:
            env["KM_RESUME_FILE"] = self.saved["checkpoint"]

    def commit(self):
        d = read(self.marker)
        if not d:
            raise ValueError("未读到完整暂停记录。")
        name = (
            self.request["slider"]["name"].strip()
            if self.kind == "slider"
            else self.target.name
        )
        plan = (
            read(self.folder / "slider-job.json")
            if self.kind == "slider"
            else read(self.target / "config.json")
        )
        total = plan.get("steps" if self.kind == "slider" else "STEPS")
        if (
            type(d.get("step")) is not int
            or d.get("steps") != total
            or not (self.saved or {}).get("step", 0) < d["step"] < total
        ):
            raise ValueError("暂停进度与原计划不符，请查看本次训练日志。")
        checkpoint = Path(d["checkpoint"])
        if self.kind == "train" and checkpoint.name != f"step_{d['step']:08d}":
            raise ValueError("检查点与暂停步数不一致。")
        record = dict(
            name=name,
            kind=self.kind,
            path=str(self.target),
            version=1,
            state="paused",
            step=d["step"],
            steps=total,
            checkpoint=str(checkpoint),
            checkpointHash=_checkpoint_stamp(checkpoint, self.target, self.kind),
            inputs=self.stamp,
            request=self.request,
            requestHash=_signature(self.request),
            updated=time.time(),
            gpu=int(self.request["form"].get("gpu_index", 0)),
        )
        if self.kind == "train":
            write(
                self.target / backend.STATUS_FILE,
                dict(state="paused", stage="train", step=d["step"]),
            )
        write(self.folder / TICKET, record)
        try:
            self.marker.unlink(missing_ok=True)
        except OSError:
            pass
        return dict(type="paused", item=public(self.folder, record))
