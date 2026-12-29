"""Private, step-boundary snapshots of a signed MOSS LoRA. No pickle or public exports."""

import hashlib
import json
import os
import random
import re
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from slider import training_signature

VERSION = "kohaku.slider.pause.v1"
ADAM = ("step", "exp_avg", "exp_avg_sq")


def _absolute(value):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("滑块暂停和恢复路径必须为绝对路径。")
    return path


def _directory(folder):
    path = folder.resolve() / "checkpoints"
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        raise ValueError("滑块断点目录不能是链接。")
    return path


def _hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _parameters(bank, opt):
    # This trainer has exactly one constant-rate AdamW group. Verify its
    # parameter order so moments cannot be silently applied to the wrong layer.
    parameters = opt.param_groups[0]["params"]
    named = {
        f"{name}.{side}": p
        for name, pair in bank.weights.items()
        for side, p in zip(("down", "up"), pair, strict=True)
    }
    if len(opt.param_groups) != 1 or list(map(id, parameters)) != list(
        map(id, named.values())
    ):
        raise ValueError("滑块优化器参数与训练投影不符。")
    return named


def _trajectory_name(key):
    if isinstance(key, int):
        return f"text.{key}"
    return f"anchor.{key[1]}"


def _snapshot(plan, folder, step, bank, opt, data):
    directory = _directory(folder)
    directory.mkdir(exist_ok=True)
    tensors = {}
    for name, p in _parameters(bank, opt).items():
        state = opt.state[p]
        if set(state) != set(ADAM) or state["step"].item() != step:
            raise ValueError("滑块 AdamW 状态不完整，无法暂停。")
        tensors[f"param.{name}"] = p.detach().cpu().contiguous()
        for field in ADAM:
            tensors[f"{field}.{name}"] = state[field].detach().cpu().contiguous()
    for key, latent in data.states.items():
        tensors[_trajectory_name(key)] = latent.detach().cpu().contiguous()
    if any(not torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError("滑块训练状态存在无效数值，无法暂停。")

    device = data.noise.device
    tensors["rng.noise"] = data.noise.get_state()
    tensors["rng.cpu"] = torch.get_rng_state()
    if data.anchor_index:
        tensors["rng.anchor"] = data.anchor_noise.get_state()
    if device.type == "cuda":
        tensors["rng.cuda"] = torch.cuda.get_rng_state(device)

    metadata = {
        "version": VERSION,
        "signature": training_signature(plan),
        "step": step,
        "steps": plan["steps"],
        "groups": opt.state_dict()["param_groups"],
        "rng": data.rng.getstate(),
        "python": random.getstate(),
    }
    with tempfile.NamedTemporaryFile(
        dir=directory, suffix=".tmp", delete=False
    ) as temp:
        staging = Path(temp.name)
    try:
        save_file(
            tensors, staging, metadata={"state": json.dumps(metadata, allow_nan=False)}
        )
        with staging.open("rb+") as out:
            os.fsync(out.fileno())
        # A fresh name for every pause: a failed resume never replaces its source.
        path = directory / f"step-{step}-{staging.stem}-{_hash(staging)}.safetensors"
        staging.rename(path)
        return path
    finally:
        staging.unlink(missing_ok=True)


def pause_if_requested(plan, folder, step, bank, opt, data):
    flag = os.environ.get("KM_PAUSE_FILE")
    if not flag or step >= plan["steps"] or not _absolute(flag).is_file():
        return False
    result = _absolute(os.environ.get("KM_PAUSE_RESULT", ""))
    print(f"正在保存滑块断点 · {step}/{plan['steps']}", flush=True)
    path = _snapshot(plan, folder, step, bank, opt, data)
    payload = dict(step=step, steps=plan["steps"], checkpoint=str(path))
    stream = tempfile.NamedTemporaryFile(dir=result.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(result)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"滑块已暂停 · {step}/{plan['steps']}", flush=True)
    return True


def _read(path, folder, plan, opt):
    directory = _directory(folder)
    match = re.fullmatch(r"step-(\d+)-[\w-]+-([0-9a-f]{64})\.safetensors", path.name)
    if (
        not match
        or path.is_symlink()
        or path.resolve().parent != directory
        or not path.is_file()
    ):
        raise ValueError("滑块断点不存在或不在原任务目录内。")
    if _hash(path) != match.group(2):
        raise ValueError("滑块断点内容已损坏，校验失败。")
    with safe_open(path, framework="pt", device="cpu") as f:
        info = json.loads(f.metadata()["state"])
        if info["version"] != VERSION or info["signature"] != training_signature(plan):
            raise ValueError("滑块断点与当前方案或素材不匹配。")
        step = info["step"]
        if (
            type(step) is not int
            or not 0 < step < plan["steps"]
            or step != int(match.group(1))
            or info["steps"] != plan["steps"]
        ):
            raise ValueError("滑块断点进度无效。")
        groups = opt.state_dict()["param_groups"]
        if info["groups"] != json.loads(json.dumps(groups)):
            raise ValueError("滑块断点优化器设置不匹配。")
        return info, {key: f.get_tensor(key) for key in f.keys()}


def _advance(order, completed, trajectory, anchor=False):
    # Both iterators are pure seeded permutations. Replaying indices requires
    # neither data loading nor a model call, and avoids serializing generators.
    pending = set()
    for _ in range(completed):
        i, visit = next(order)
        key = ("anchor", i) if anchor else i
        if trajectory and (visit + 1) % trajectory:
            pending.add(key)
        else:
            pending.discard(key)
    return pending


def _random_state(serialized):
    version, state, gaussian = serialized
    return version, tuple(state), gaussian


def _rewind_metrics(folder, completed):
    # A previous retry might have stopped after the last durable checkpoint.
    # Retain the committed prefix only. Logs are not required to resume.
    path = folder / "metrics.jsonl"
    if not path.is_file() or path.is_symlink():
        return
    with path.open("r+b") as f:
        offset = 0
        last = None
        for line in f:
            try:
                step = json.loads(line)["step"]
                if step > completed:
                    break
            except (ValueError, KeyError, TypeError):
                break
            offset += len(line)
            if step == completed:
                last = line
        if f.seek(0, os.SEEK_END) > offset:
            f.truncate(offset)
    progress = folder / "slider-progress.json"
    if last is not None and not progress.is_symlink():
        progress.write_bytes(last.rstrip())


@torch.no_grad()
def restore_if_requested(plan, folder, bank, opt, data, sequence):
    source = os.environ.get("KM_RESUME_FILE")
    if not source:
        if plan.get("resume_required"):
            raise ValueError("缺少原滑块断点，已阻止从头训练。")
        return 0
    try:
        info, tensors = _read(_absolute(source), folder, plan, opt)
        completed = info["step"]

        def take(key, shape, dtype=torch.float32):
            value = tensors.pop(key)
            if (
                value.shape != shape
                or value.dtype != dtype
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"滑块断点张量无效 · {key}")
            return value

        params = _parameters(bank, opt)
        weights = {}
        moments = {}
        for idx, (name, p) in enumerate(params.items()):
            weights[name] = take(f"param.{name}", p.shape)
            moments[idx] = {
                field: take(f"{field}.{name}", () if field == "step" else p.shape)
                for field in ADAM
            }
            state = moments[idx]
            if state["step"].item() != completed or (state["exp_avg_sq"] < 0).any():
                raise ValueError(f"滑块断点优化器状态无效 · {name}")

        pending = _advance(
            sequence, completed, plan["trajectory"] if plan["mode"] == "text" else 0
        )
        if data.anchor_index:
            pending.update(
                _advance(data.anchor_order, completed, plan["trajectory"], True)
            )
        shape = ((plan["size"] // 16) ** 2, 128)
        latents = {k: take(_trajectory_name(k), shape) for k in pending}
        generators = [("noise", data.noise), ("cpu", torch.default_generator)]
        if data.anchor_index:
            generators.append(("anchor", data.anchor_noise))
        if data.noise.device.type == "cuda":
            index = data.noise.device.index
            if index is None:
                index = torch.cuda.current_device()
            generators.append(("cuda", torch.cuda.default_generators[index]))
        rngs = [
            (g, take("rng." + key, g.get_state().shape, torch.uint8))
            for key, g in generators
        ]
        if tensors:
            raise ValueError("滑块断点含多余数据。")
        for g, state in rngs:
            g.set_state(state)
        random.setstate(_random_state(info["python"]))
        data.rng.setstate(_random_state(info["rng"]))
        data.states = latents
        for name, p in params.items():
            p.copy_(weights[name])
        opt.load_state_dict(
            {"state": moments, "param_groups": opt.state_dict()["param_groups"]}
        )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"滑块断点无法恢复，原文件已保留 · {exc}") from exc
    _rewind_metrics(folder, completed)
    print(
        f"已恢复滑块断点 · {completed}/{plan['steps']}，从第 {completed + 1} 步继续。",
        flush=True,
    )
    return completed
