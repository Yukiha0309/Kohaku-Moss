"""Persistent pause for the launcher's single-process MOSS training command.

The native callback runner is called after the whole accumulation group,
optimizer, EMA and data cursor have advanced. Its regular callbacks (including
scheduled checkpoints) run first. A successful pause unwinds the training
driver through entry.worker's normal resource cleanup, bypassing final export.
"""

import json
import os
import tempfile
from pathlib import Path


class _Paused(Exception):
    def __init__(self, state, steps, checkpoint):
        super().__init__(f"paused at step {state.step}")
        self.state = state
        self.result = dict(step=state.step, steps=steps, checkpoint=str(checkpoint))


def _path(name):
    value = os.environ.get(name, "")
    if not Path(value).is_absolute():
        raise ValueError(f"{name} 需要绝对路径。")
    return Path(value)


def _verify(path, root, steps, expected=None, ema=False):
    """Refuse incomplete, foreign or terminal checkpoints before any resume."""
    path = Path(path)
    if (
        not path.is_absolute()
        or not path.is_dir()
        or path.is_symlink()
        or getattr(path, "is_junction", lambda: False)()
        or path.resolve().parent != Path(root).resolve()
    ):
        raise ValueError("恢复检查点不在本次训练的 checkpoints 目录中。")
    names = ["trainable.safetensors", "state.json", "rng.0.pt", "optim.pt"]
    if ema:
        names.append("ema.safetensors")
    for name in names:
        file = path / name
        if not file.is_file() or file.is_symlink() or not file.stat().st_size:
            raise ValueError(f"训练检查点缺少完整的 {name}。")
    saved = json.loads((path / "state.json").read_text(encoding="utf-8"))
    step = saved.get("step") if isinstance(saved, dict) else None
    cursor = saved.get("loader") if isinstance(saved, dict) else None
    if (
        type(step) is not int
        or not 0 < step < steps
        or path.name != f"step_{step:08d}"
        or (expected is not None and step != expected)
        or not isinstance(cursor, dict)
        or type(cursor.get("start")) is not int
        or cursor["start"] < 0
        or "seed" not in cursor
        or any(
            type(saved.get(k)) is not int or saved[k] < 0
            for k in ("tokens", "samples", "joint_sq", "text_tokens")
        )
        or saved.get("world", 1) != 1
    ):
        raise ValueError("训练检查点的步号或数据进度无效，无法续训。")
    return saved


def _commit(result_path, result):
    # No half-written success marker if the process is killed during save.
    with tempfile.NamedTemporaryFile(
        dir=result_path.parent, mode="w", encoding="utf-8", delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(result, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(result_path)
    finally:
        tmp.unlink(missing_ok=True)


def _save(driver, state):
    ckpt = driver.checkpoints
    path = (Path(ckpt.root) / f"step_{state.step:08d}").absolute()
    if not ckpt.saved(state.step):
        # A scheduled checkpoint already ran if due. For a pause-only save
        # keep all native parts and retention, but omit the optional export.
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"已有同名检查点，未覆盖 {path}")
        after = ckpt.after_save
        ckpt.after_save = lambda *_: None
        try:
            ckpt.save(state.step, driver.parts(state))
        finally:
            ckpt.after_save = after
        if not ckpt.saved(state.step):
            # Native save can log an I/O failure and return without raising.
            raise OSError("未能保存暂停检查点。请检查输出目录与磁盘空间。")
    _verify(
        path,
        ckpt.root,
        driver.steps,
        expected=state.step,
        ema=bool(getattr(driver.parts.ema, "tags", ())),
    )
    return path.resolve()


def _stable_norm(trainable):
    """Give this model the same modulated RMSNorm on cold and warm steps.

    The cached Triton/Inductor chooser can still dispatch to a compiled
    graph with TUNE=off. Recreating that graph after resume changed the
    first FFN input even with identical attention output and modulation.
    Keep the model's own Bound (including its backend fallback), bypassing
    only its automatic choice of compiled RMSNorm. Never edit the global
    chooser or its tuning table.
    """
    ops = getattr(getattr(trainable, "model", None), "ops", None)
    op = getattr(ops, "rms_norm_mod", None)
    chooser = getattr(op, "fn", None)
    if (
        getattr(op, "backend", None) == "triton"
        and getattr(chooser, "name", None) == "choice_triton_rms_norm_mod"
        and chooser.pinned is None
    ):
        op.fn = chooser.impls["kernel"]
        print("[Kohaku] 断点续训使用一致的 Triton RMSNorm 调制内核", flush=True)


def _watch(driver, request, control=None):
    _stable_norm(driver.parts.trainable)
    callbacks = driver.runner.run
    if control is not None:
        # Parts.extra is folded into state.json by the native writer, including
        # scheduled checkpoints which can also become pause checkpoints.
        extra = driver.parts.extra
        driver.parts.extra = lambda: dict(extra(), kohaku_memory=control.state_dict())

    def on_step(state, out):
        callbacks(state, out)
        if 0 < state.step < driver.steps and request.is_file():
            print(f"[Kohaku] 正在保存第 {state.step} 步的暂停检查点", flush=True)
            raise _Paused(state, driver.steps, _save(driver, state))

    driver.runner.run = on_step
    return driver


def _resume_loader(make_loader):
    # Restarting the stateless loader constructs one extra DataLoader iterator.
    # Isolate its worker base-seed draw from the restored CPU training generator.
    def create(loader):
        import torch

        data = make_loader(loader)
        if data.generator is None:
            data.generator = torch.Generator(device="cpu").set_state(
                torch.get_rng_state()
            )
        return data

    return create


def _resume_counters(runner, saved):
    """A fresh metrics window must not count all pre-pause samples a second time."""
    import time

    from kohakumoss.parallel.telemetry.report import RankReport
    from kohakumoss.training.callbacks.monitor import (
        FeedWait,
        TextEncodeStats,
        Throughput,
        VaeEncodeStats,
    )
    from kohakumoss.training.callbacks.transfer import TransferStats

    now = time.perf_counter()
    for cb in runner.ordered:
        if isinstance(cb, Throughput):
            cb.mark = tuple(
                saved[k]
                for k in ("tokens", "samples", "joint_sq", "text_tokens", "step")
            )
            cb.t0 = now
        elif isinstance(cb, RankReport):
            cb.mark = {k: saved[k] for k in cb.mark}
            cb.t0 = now
        elif isinstance(cb, (TransferStats, TextEncodeStats, VaeEncodeStats, FeedWait)):
            cb.step0 = saved["step"]
            if hasattr(cb, "t0"):
                cb.t0 = now


def install(control=None):
    """Called in the command's own process before scripts/train/moss.py imports run."""
    if not os.environ.get("KM_PAUSE_FILE"):
        return
    request = _path("KM_PAUSE_FILE")
    result = _path("KM_PAUSE_RESULT")
    if request.resolve() == result.resolve():
        raise ValueError("暂停请求和保存结果需要不同路径。")
    resume = _path("KM_RESUME_FILE") if os.environ.get("KM_RESUME_FILE") else None

    from kohakumoss.training import entry
    from kohakumoss_data.loader.stateless import Loader

    original = entry.run

    def run(config):
        if config.get("PARALLEL", "none") != "none" or config.get("ENCODE_DEVICES"):
            raise ValueError("此暂停方式仅适用于启动器的单进程训练。")
        if resume is not None:
            root = Path(config["OUTPUT_DIR"]) / entry.run_name(config) / "checkpoints"
            saved = _verify(resume, root, config["STEPS"], ema=bool(config.get("EMA")))
            if control is not None and "kohaku_memory" in saved:
                control.load_state_dict(saved["kohaku_memory"])
            config = dict(config, RESUME=str(resume.resolve()))

        build_driver = entry.build_driver
        make_loader = Loader._loader

        def build(*args, **kwargs):
            driver = build_driver(*args, **kwargs)
            if resume is not None:
                _resume_counters(driver.runner, saved)
            return _watch(driver, request, control)

        entry.build_driver = build
        if resume is not None:
            Loader._loader = _resume_loader(make_loader)
        try:
            return original(config)
        except _Paused as paused:
            _commit(result, paused.result)
            print(f"[Kohaku] 已暂停，检查点 {paused.result['checkpoint']}", flush=True)
            return paused.state
        finally:
            entry.build_driver = build_driver
            Loader._loader = make_loader

    entry.run = run
