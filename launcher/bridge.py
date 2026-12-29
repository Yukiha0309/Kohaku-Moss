"""Line-delimited JSON worker. Each long task has its own Windows job and output."""

import gc
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import continuation
from core import (
    ROOT,
    STATE,
    backend,
    config,
    defaults,
    folders,
    history,
    measured,
    metrics,
    peak,
    presets,
    read,
    recommendations,
    save_profile,
    settings,
    summary,
    tail,
    trials,
    write,
)

StageProcess = backend.StageProcess
active_session = None

ACTIVE = {"running", "starting", "stopping"}
ACTIONS = {
    "workbenchUpdate",
    "inspectData",
    "splitData",
    "precision",
    "plan",
    "audit",
    "migrate",
    "fill",
    "smoke",
    "tune",
    "train",
    "resume",
    "forgetPause",
    "doctor",
    "validate",
}
STAGES = {
    "numerics": "对照 FP32 基准",
    "validate": "校验训练配置",
    "cache_latents": "补全图像缓存",
    "cache_text": "补全文本缓存",
    "train": "训练",
    "doctor": "检查工具链与内核",
}


class Stopped(Exception):
    pass


def send(**data):
    print("@KM" + json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def progress(message, **extra):
    send(progress=message, **extra)


def check_stop():
    if stop.exists():
        raise Stopped("已停止任务，保留已完成的文件。")


def run_stage(cmd, directory, stage, description=None, train=False, trial=False):
    check_stop()
    title = description or STAGES[stage]
    env = os.environ.copy()
    for key in continuation.VARIABLES:
        env.pop(key, None)
    can_pause = bool(
        active_session
        and stage == "train"
        and not trial
        and (train or (directory / "slider-job.json").is_file())
    )
    if can_pause:
        active_session.prepare(directory, env)
    guide = None
    eta = None
    if train and not trial:
        from guidance import safe_snapshot, tracker_for

        guide = tracker_for(directory)
    if stage == "train" and not trial:
        from training_eta import TrainingETA

        eta = TrainingETA(directory, getattr(guide, "cfg", {}) or {})

    def preview(runtime=None):
        if guide is None:
            return {}
        return dict(runPath=str(directory), guide=safe_snapshot(guide, runtime))

    progress(title, stage=stage, canPause=can_pause, **preview())
    log = directory / "desktop_training.log"
    started = time.monotonic()
    with log.open("a", encoding="utf8", buffering=1) as f:
        f.write("\n=== " + stage + " ===\n")
        proc = StageProcess(cmd, ROOT, f, env)
        try:
            if train:
                write(
                    directory / backend.STATUS_FILE,
                    dict(state="running", stage=stage, pid=proc.pid),
                )
            while True:
                check_stop()
                try:
                    code = proc.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = int(time.monotonic() - started)
                    if trial and elapsed > 1800:
                        raise ValueError("单组短训超过 30 分钟，已停止。")
                    if elapsed % 2 == 0:
                        if (
                            stage == "train"
                            and (directory / "slider-job.json").exists()
                        ):
                            rows = [read(directory / "slider-progress.json")]
                        else:
                            rows = metrics(directory) if stage == "train" else []
                        pending = can_pause and active_session.flag.exists()
                        runtime = (
                            (read(directory / "runtime.json") or None)
                            if stage == "train"
                            else None
                        )
                        progress(
                            "本步结束后将保存进度并释放显存" if pending else title,
                            stage=stage,
                            canPause=can_pause and not pending,
                            elapsed=elapsed,
                            eta=eta.safe(rows[-1]) if eta and rows else None,
                            last=rows[-1] if rows else {},
                            log=tail(log, 2300),
                            durations=read(directory / "kohaku_times.json"),
                            peak=peak(rows, "vram_peak_alloc"),
                            reserved=peak(rows, "vram_peak_reserved"),
                            devicePeak=peak(rows, "vram_device"),
                            runtime=runtime,
                            **preview(runtime),
                        )
        finally:
            proc.close()
        f.write("\n=== " + stage + ": exit " + str(code) + " ===\n")
    if can_pause and not code and active_session.marker.is_file():
        raise continuation.Paused()
    check_stop()
    if code:
        lines = tail(log).strip().splitlines()
        desc = next(
            (
                s.strip()
                for s in reversed(lines)
                if s.strip() and not s.startswith("===")
            ),
            str(code),
        )
        raise RuntimeError(title + "失败 · " + desc[:380])


def emit_configs(folder, cfg, v, build=False, *, training_plan=True):
    import layer_plan

    # Encoding and static validation must work before calibration exists.
    chosen = layer_plan.emit(v, cfg, folder) if training_plan else {}
    if chosen:
        progress("已生成训练优化方案", layerPlan=chosen)
    backend.write_config(folder / "config.py", cfg)
    write(folder / "config.json", cfg)
    if build:
        for kind, c in zip(("latents", "text"), presets.cache_configs(cfg, v)):
            backend.write_config(
                folder / f"cache_{kind}.py", c, f"scripts/data/cache_{kind}.py"
            )
    write(
        folder / "desktop_pipeline.json",
        dict(build_cache=build, gpu_index=int(v["gpu_index"])),
    )
    return layer_plan.wrap(
        backend.pipeline_commands(folder / "config.py"), folder, chosen
    )


def needs(result):
    return [name for name in ("latents", "text") if result[name]["missing"]]


def fingerprint():
    import importlib.metadata as meta

    out = {}
    for p in ("torch", "triton-windows", "tilelang", "kohakuvault", "kohakumoss"):
        try:
            out[p] = meta.version(p)
        except meta.PackageNotFoundError:
            pass
    if not (ROOT / ".git").exists():
        out["commit"] = read(ROOT / "launcher/resources.json").get("trainer", "本地")
        return out
    try:
        out["commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=4,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def recent_reports():
    """Only completed benchmark summaries belong in the performance view."""
    items = []
    for location in sorted(STATE.glob("*/result.json"), reverse=True):
        data = read(location)
        if data.get("type") not in ("smoke", "tune", "precision") or not data.get(
            "results"
        ):
            continue
        if data.get("version") == "2.0.0" and not any(
            x.get("ok") for x in data["results"]
        ):
            continue
        if (
            data.get("type") == "tune"
            and not all(x.get("ok") for x in data["results"])
            and not data.get("date")
        ):
            continue
        data.setdefault("date", int(location.stat().st_mtime * 1000))
        data.setdefault("version", "2.0.0")
        items.append(data)
        if len(items) == 12:
            break
    return items


def short_config(form, base, folder, name, steps):
    cfg, _ = config(form)
    cfg.update(
        DATASETS=base["DATASETS"],
        CACHE_DIR=base["CACHE_DIR"],
        STEPS=steps,
        OUTPUT_DIR=str(folder),
        RUN_NAME=name,
        NUM_WORKERS=0,
        DATA_SCAN_WORKERS=1,
        FINAL_CHECKPOINT=False,
        SAVE_FORMAT="none",
        SAVE_EVERY=0,
        SAVE_MINUTES=0,
        SAMPLE_EVERY=0,
        SAMPLE_AT_START=False,
        SAMPLE_PROMPTS=[],
        SAMPLE_NEGATIVE="",
        CHECKPOINT_EXPORT=False,
        VALIDATE_EVERY=0,
        LOG_EVERY=1,
        METRICS_EVERY=1,
        METRICS_LEVEL="debug",
        SCHEDULE={"mode": "constant", "warmup": 0},
        RESUME="",
    )
    return cfg


def benchmark(v, base, info, folder, tune):
    import engine_plus
    import torch

    gpu = torch.cuda.get_device_properties(0)
    capacity = gpu.total_memory / 2**30
    rows = []
    steps = presets.integer(v, "test_steps", 3)
    if steps > 32:
        raise ValueError("短训步数须在 3 ～ 32 之间。")
    import precision_lab

    cases = trials(v, tune)
    limit = float(v["error_limit"]) if tune else 4.0
    if not 0.1 <= limit <= 30:
        raise ValueError("精度容差请填 0.1 到 30 之间的百分数。")
    calibration = {}
    if tune and v["precision"] == "bf16" and gpu.major >= 8:
        file = folder / "precision.json"
        run_stage(
            [
                sys.executable,
                "-B",
                "-u",
                str(ROOT / "launcher" / "precision_lab.py"),
                str(file),
            ],
            folder,
            "numerics",
            trial=True,
        )
        calibration = {x["label"]: x for x in read(file)["results"]}
    if v["algorithm"] == "full":
        raise ValueError("性能短训支持 LoRA / DoRA。")
    result = dict(
        type="tune" if tune else "smoke",
        gpu=gpu.name,
        capacity=capacity,
        packages=fingerprint(),
        protocol="KM-TRAIN-1",
        limit=limit,
        seed=int(v["seed"]),
        rank_plan=v["rank_plan"],
        protect=v["protect"],
        workload=info.get("workload", ""),
        warmup=1,
        steps=steps,
        images=info["subset"],
        algorithm=v["algorithm"],
        rank=int(v["dim"]),
        target=base["TARGET_AREA"],
        precision=v["precision"],
        base_precision=v["base_precision"],
        batching=v["batching"],
        batch_size=int(v["batch_size"]),
        grad_acc=base["GRAD_ACC"],
        tune=v["tune"],
        variant=v["variant"],
        optimizer=v["optimizer"],
        results=rows,
    )
    for i, (label, form) in enumerate(cases):
        check_stop()
        name = "trial-" + str(i + 1)
        dest = folder / name
        dest.mkdir()
        cfg = short_config(form, base, folder, name, steps)
        cmds = emit_configs(dest, cfg, form)
        opts = {
            key: form[key]
            for key in (
                "stream_override",
                "stream_resident",
                "max_tokens",
                "int8_compute",
                "cuda_rows",
                "dx_kernel",
                "attn_grad",
                "bf16_mib",
                "int8_dgrad",
                "base_precision",
                "rank_plan",
                "protect",
                "slot_plan",
                "kernel",
                "memory",
            )
        }
        opts.update({k: form[k] for k in engine_plus.DEFAULTS})
        if opts["slot_plan"] not in engine_plus.DYNAMIC:
            opts["slot_plan"] = "fixed"
        mode = precision_lab.mode(form)
        reference = calibration.get(mode)
        record = dict(id=i, label=label, form=opts, ok=False, format=mode)
        if reference and reference.get("ok"):
            record["errors"] = {k: reference[k] for k in ("output", "gradient", "loss")}
            record["eligible"] = max(record["errors"].values()) <= limit
        elif tune:
            record["eligible"] = False
        if form["protect"] != "off" or form["rank_plan"] == "auto":
            lp = read(dest / "layer_plan.json")
            record.update(projection=lp.get("projection"), ranks=lp.get("ranks"))
            if "adaptive" in lp:
                a = lp["adaptive"]
                record.update(
                    mask=a["mask"], denseCount=len(a["selected"]), extraMiB=a["extra"]
                )
        try:
            from kohakumoss.cli.config.validate import TRAIN, problems, script_defaults

            errors = problems(TRAIN, {**script_defaults(ROOT, TRAIN), **cfg})
            if errors:
                raise ValueError(str(errors[0]))
            run_stage(
                cmds[-1][1],
                dest,
                "train",
                f"{i + 1} / {len(cases)}  ·  {label}  ·  {steps} 步",
                trial=True,
            )
            observed = metrics(dest)
            if form["cuda_rows"] == "verified":
                record["cudaRows"] = read(dest / "cuda_rows.json")
            if "verified" in (form["dx_kernel"], form["attn_grad"]):
                record["backward"] = read(dest / "backward.json")
            if engine_plus.enabled(form):
                record["runtime"] = read(dest / "runtime.json")
            record.update(measured(observed, steps), ok=True)
            record["firstLoss"] = observed[0].get("loss")
            record["firstGrad"] = observed[0].get("grad_norm")
            record["medianLoss"] = statistics.median(r["loss"] for r in observed[1:])
        except Stopped:
            raise
        except (ValueError, RuntimeError) as exc:
            reason = (
                "显存不足"
                if "out of memory" in tail(dest / "desktop_training.log").lower()
                else "校验或运行失败"
            )
            record.update(reason=reason)
            progress(str(exc)[:520], log=tail(dest / "desktop_training.log", 2200))
        rows.append(record)
        result["picks"] = recommendations(rows, capacity)
        write(folder / "partial.json", result)
        progress(label + ("完成" if record["ok"] else "未通过"), partial=result)
    result.update(version="2.1.0", date=int(time.time() * 1000))
    return result


def fill_offline(v, folder):
    """Build only absent encodings. No adapter plan, training directory or steps."""
    from cache_ops import inspect

    cfg, _ = config(v)
    folder.mkdir(parents=True, exist_ok=True)
    for operation in ("fill", "audit"):
        with tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as tmp:
            info = inspect(cfg, Path(tmp), operation, progress, check_stop)
            gc.collect()
        check_stop()
        progress("已核对图像与文本缓存", cache=info)
        if any(info[k]["bad"] for k in ("latents", "text")):
            raise ValueError(
                "发现损坏的缓存，请在「图集与缓存」选择新的缓存目录。原文件已保留。"
            )
        missing = needs(info)
        if not missing:
            return dict(type="fill", **info)
        if operation == "audit":
            raise ValueError("补全后仍有缺失，请到「缓存管理」逐条核验图集与编码参数。")
        commands = emit_configs(folder, cfg, v, True, training_plan=False)
        allowed = {"validate", *("cache_" + name for name in missing)}
        for stage, cmd in commands:
            if stage in allowed:
                check_stop()
                run_stage(cmd, folder, stage)


def prepare_adaptive(v, folder, action, refresh):
    import adaptive
    import layer_plan
    from cache_ops import inspect

    adaptive.validate(v)
    model = layer_plan.source(v)
    if v["protect"] == "adaptive2" or v["residual"] == "mse":
        from mixed_precision import original_model

        original_model(model)
    depth = layer_plan.slots(v)["depth"]
    base, output = config(v)
    if action == "train" and output.exists():
        raise ValueError("该运行名已存在，请更换名称，旧任务不会被覆盖。")
    measure = action in ("plan", "train")
    if measure and v["cache_action"] == "build":
        progress("精度校准前先检查并补全离线缓存")
        fill_offline(v, folder / "encoding")
        check_stop()
    with tempfile.TemporaryDirectory(
        dir=folder, prefix="cal-", ignore_cleanup_errors=True
    ) as tmp:
        info = inspect(base, Path(tmp), "calibration", progress, check_stop)
        gc.collect()
        check_stop()
        if any(info[k]["bad"] for k in ("latents", "text")):
            raise ValueError("校准样本的缓存已损坏，请换一个缓存目录并补全。")
        if needs(info):
            raise ValueError(
                "精度校准需要离线缓存。请在「缓存管理」点「补全缺失缓存」，或将「启动时处理」改为「自动补全缺失项」。"
            )
        key = adaptive.signature(v, model, info)
        report = STATE / "calibration" / (key + ".json")
        cached = read(report)
        if refresh or cached.get("key") != key:
            if not measure:
                raise ValueError(
                    "当前权重、样本或参数尚未校准。请在显存与性能中点击「校准并预览」。"
                )
            pilot = dict(
                v,
                _keep_text=v["refine"] == "tail",
                refine="off",
                mlp_kernel="off",
                lora_kernel="off",
                checkpoint_plan="off",
                fwd_kernel="off",
                opt_fuse="off",
                token_plan="fixed",
                lr_control="fixed",
                attn_reuse="off",
                slot_plan="fixed",
                protect="off",
                cuda_rows="off",
                dx_kernel="off",
                attn_grad="off",
                grad_acc="1",
                tune="off",
            )
            pilot.update(
                stream_override="ring",
                stream_resident=str(min(16, depth, int(v["stream_resident"]))),
            )
            dest = folder / "pilot"
            dest.mkdir()
            cfg = short_config(pilot, base, folder, "pilot", 2)
            cmd = emit_configs(dest, cfg, pilot)[-1][1]
            write(
                dest / "probe_input.json",
                dict(
                    model=str(model),
                    depth=depth,
                    mode=v["int8_dgrad"] if v["int8_compute"] == "on" else "weight",
                    compare=v["protect"] == "adaptive2",
                    compensate=v["residual"] == "mse",
                ),
            )
            index = cmd.index("-c") + 1
            cmd[index] = cmd[index].replace(
                "from kohakuengine.cli import main; main()",
                "import sys;sys.path.insert(0,'launcher');import calibrate;calibrate.run("
                + repr(str(dest))
                + ")",
            )
            run_stage(
                cmd,
                dest,
                "train",
                "采集两步实际梯度，逐层回放 BF16 与 INT8",
                trial=True,
            )
            observed = metrics(dest)
            if len(observed) != 2 or any(
                not all(
                    math.isfinite(r.get(k, math.nan)) for k in ("loss", "grad_norm")
                )
                or r.get("skipped_steps")
                or r.get("nonfinite_steps")
                for r in observed
            ):
                raise ValueError("校准短训异常，未采用该结果。")
            rows = json.loads((dest / "observed.json").read_text("utf8"))
            adaptive.validate_rows(rows, depth)
            cached = dict(
                key=key,
                depth=depth,
                pool=info["subset"],
                steps=2,
                rows=rows,
                mode=v["int8_dgrad"] if v["int8_compute"] == "on" else "weight",
                compensated=v["residual"] == "mse",
            )
            report.parent.mkdir(exist_ok=True)
            check_stop()
            write(report, cached)
        else:
            progress("已匹配当前模型与样本的实测校准")
            adaptive.validate_rows(cached["rows"], depth)
        return dict(v, _calibration=cached)


def worker(req, folder):
    action = req["action"]
    v = defaults(req.get("form") or settings())
    # Use the existing host's cancellable validate/train channels. These tasks
    # never invoke ordinary dataset/cache construction or mutate its profile.
    if "slider" in req:
        from slider import dispatch

        return dispatch(req, v, folder, run_stage, check_stop)
    requested = v
    import engine_plus

    if action == "fill":
        return fill_offline(v, folder)
    if v["protect"] in engine_plus.ADAPTIVE and action in (
        "plan",
        "validate",
        "smoke",
        "tune",
        "train",
    ):
        engine_plus.validate_residency(v)
        if action == "validate":
            import adaptive
            import layer_plan

            adaptive.validate(v)
            model = layer_plan.source(v)
            if v["protect"] == "adaptive2" or v["residual"] == "mse":
                from mixed_precision import original_model

                original_model(model)
        else:
            v = prepare_adaptive(
                v, folder, action, action == "plan" and req.get("refresh") is True
            )
    if action in ("inspectData", "splitData"):
        import dataset_lab

        return (
            dataset_lab.scan(v, folder, progress, check_stop)
            if action == "inspectData"
            else dataset_lab.split(req, progress, check_stop)
        )
    if action == "precision":
        import precision_lab

        return precision_lab.run(progress, check_stop)
    if action == "plan":
        import layer_plan

        v, estimate = layer_plan.auto(v)
        if engine_plus.enabled(v):
            config(v)
        if v["protect"] not in engine_plus.ADAPTIVE and (
            v["residual"] == "mse" or v["refine"] == "tail"
        ):
            from mixed_precision import original_model

            original_model(layer_plan.source(v))
        if estimate is None:
            estimate = layer_plan.slots(v)
        info = layer_plan.plan(v)
        return dict(type="plan", slots=estimate, **info)
    if action == "doctor":
        target = folder / "doctor.json"
        run_stage(
            [
                sys.executable,
                "-u",
                "-m",
                "kohakumoss.cli.doctor",
                "--json",
                str(target),
            ],
            folder,
            "doctor",
        )
        data = read(target)
        if not data:
            raise ValueError("未生成诊断报告。")
        return dict(
            type="doctor",
            **{
                k: data.get(k)
                for k in (
                    "devices",
                    "packages",
                    "torch_cuda",
                    "backend_status",
                    "missing",
                    "python",
                    "compilers",
                )
            },
        )
    if action in ("validate", "train", "smoke", "tune"):
        import layer_plan

        v, estimate = layer_plan.auto(v)
        if estimate:
            progress(f"按空闲显存预估 {estimate['n']} 个驻留槽位", slots=estimate)
    cfg, path = config(v)
    if action == "train" and path.exists():
        raise ValueError("该运行名已存在，请更换名称，旧任务不会被覆盖。")
    if action == "validate":
        pending = v["protect"] in engine_plus.ADAPTIVE
        commands = emit_configs(
            folder, cfg, v, v["cache_action"] == "build", training_plan=not pending
        )
        run_stage(commands[0][1], folder, "validate")
        return dict(
            type="validate",
            calibration=pending,
            exists=path.exists(),
            knobs={
                k: cfg[k]
                for k in (
                    "METRICS_LEVEL",
                    "TARGET_AREA",
                    "INT8_COMPUTE",
                    "SAMPLE_BATCH",
                    "GRAD_ACC",
                )
            },
        )
    todo = []
    from cache_ops import inspect

    with tempfile.TemporaryDirectory(
        dir=folder, prefix="private-", ignore_cleanup_errors=True
    ) as tmp:
        if action != "train" or v["cache"] == "offline":
            progress("正在加载训练器与缓存检查模块")
            info = inspect(cfg, Path(tmp), action, progress, check_stop)
            gc.collect()
            check_stop()
            progress("图集索引已检查", cache=info)
            if action in ("audit", "migrate"):
                return dict(type=action, **info)
            if any(info[k]["bad"] for k in ("latents", "text")):
                raise ValueError(
                    "缓存包含损坏项，请指定新的缓存目录重新构建，原文件不会被覆盖。"
                )
            todo = needs(info)
            if action in ("smoke", "tune"):
                if todo:
                    raise ValueError("短训样本的离线缓存不全，请先补全缓存。")
                return benchmark(v, cfg, info, folder, action == "tune")
            if action == "train" and todo and v["cache_action"] == "skip":
                raise ValueError("缓存不全，已按跳过构建设置中止。请先补全缓存。")
        check_stop()
        if action != "train":
            raise ValueError("未知的训练操作")
        if path.exists():
            raise ValueError("同名任务已存在。")
        path.mkdir(exist_ok=False, parents=True)
        target = path
        # Only persist the user's ceiling, never a temporary VRAM estimate.
        save_profile(
            defaults(requested if v["slot_plan"] in engine_plus.DYNAMIC else v)
        )
        stage = "validate"
        try:
            commands = emit_configs(target, cfg, v, bool(todo))
            for stage, cmd in commands:
                if stage.startswith("cache_") and stage[6:] not in todo:
                    continue
                started = time.monotonic()
                try:
                    run_stage(cmd, target, stage, train=True)
                finally:
                    times = read(target / "kohaku_times.json")
                    times[stage] = round(time.monotonic() - started, 2)
                    write(target / "kohaku_times.json", times)
        except continuation.Paused:
            raise
        except BaseException as err:
            write(
                target / backend.STATUS_FILE,
                dict(
                    state="cancelled" if isinstance(err, Stopped) else "failed",
                    stage=stage,
                    exit_code=130 if isinstance(err, Stopped) else 1,
                ),
            )
            raise
        write(
            target / backend.STATUS_FILE,
            dict(state="completed", stage="train", exit_code=0),
        )
        return dict(type=action, run=summary(target))


def resume_formal(target):
    """Rebuild the trusted launcher command, retaining the run's frozen plan."""
    import layer_plan

    commands = layer_plan.wrap(
        backend.pipeline_commands(target / "config.py"),
        target,
        read(target / "layer_plan.json"),
    )
    stage, cmd = commands[-1]
    if stage != "train":
        raise ValueError("无法找到原始训练命令。")
    started = time.monotonic()
    try:
        run_stage(cmd, target, "train", "从暂停进度继续训练", train=True)
    finally:
        times = read(target / "kohaku_times.json")
        times[stage] = round(times.get(stage, 0) + time.monotonic() - started, 2)
        write(target / "kohaku_times.json", times)
    write(
        target / backend.STATUS_FILE,
        dict(state="completed", stage="train", exit_code=0),
    )
    return dict(type="train", run=summary(target))


def main(req):
    global stop, active_session
    if Path(sys.executable).resolve().is_relative_to(ROOT / ".km"):
        backend.training_python = lambda: Path(sys.executable)
    action = req["action"]
    if action == "watchRun":
        from run_watch import snapshot

        return snapshot(req.get("path"))
    STATE.mkdir(exist_ok=True, parents=True)
    if action == "paused":
        return continuation.list_paused(STATE)
    if action in ("workbenchInfo", "workbenchNotice"):
        from updates import Updates

        client = Updates()
        return client.info() if action == "workbenchInfo" else client.notice(req.get("repository"))
    if action == "boot":
        try:
            from updates import Updates

            update_info = Updates().info()
        except (ImportError, OSError, ValueError, KeyError, TypeError):
            # A missing update component must not prevent local training.
            update_info = None
        return dict(
            updates=update_info,
            form=settings(),
            runs=history(),
            paused=continuation.list_paused(STATE),
            optimizers=presets.OPTIMIZERS,
            packages=fingerprint(),
            reports=recent_reports(),
        )
    if action == "materials":
        from dataset_lab import page

        return page(req)
    if action == "lastData":
        for f in sorted(STATE.glob("*/inventory.json"), reverse=True):
            view = read(f.parent / "result.json")
            if (
                view.get("type") == "inspectData"
                and Path(view.get("root", "")).resolve()
                == Path(req.get("path", "")).resolve()
            ):
                return view
        return {}
    if action == "history":
        return history()
    if action == "sliderHistory":
        jobs = []
        for path in sorted(STATE.glob("*/slider-job.json"), reverse=True):
            result = read(path.parent / "result.json")
            if result.get("type") == "sliderTrain":
                jobs.append(result)
            if len(jobs) >= 8:
                break
        return jobs
    if action == "exposure":
        from exposure import estimate

        return estimate(
            defaults(req.get("form")),
            target=req.get("target"),
            refresh=req.get("refresh") is True,
            previous=req.get("previous"),
        )
    if action == "residency":
        from guidance import residency

        try:
            return residency(
                defaults(req.get("form")), req.get("hardware") or {}, req.get("caption")
            )
        except (OSError, ValueError, LookupError, ArithmeticError, TypeError):
            return dict(note="暂时不能计算，请检查 DiT 权重、显存和组批参数。")
    if action in ("detail", "sampleIndex", "sampleImages"):
        if action != "detail" and req.get("watch") is True:
            from run_watch import validate

            p, _ = validate(req["path"])
        else:
            p = Path(req["path"]).resolve()
            if p not in folders():
                raise ValueError("记录不存在。")
        if action == "sampleIndex":
            from sample_gallery import index

            return index(p)
        if action == "sampleImages":
            from sample_gallery import images

            if "strip" in req:
                # One interpreter and a bounded reply for comparing the same
                # prompt across several steps. Never accept paths from a card.
                strip = req["strip"]
                if (
                    not isinstance(strip, list)
                    or not 1 <= len(strip) <= 8
                    or not all(isinstance(i, dict) for i in strip)
                ):
                    raise ValueError("每次可对比 1 至 8 轮采样。")
                return [images(p, i.get("step"), [i.get("name")]) for i in strip]
            return images(
                p, req.get("step"), req.get("names"), large=req.get("large") is True
            )
        return summary(p, detail=True)
    if action == "save":
        save_profile(defaults(req["form"]))
        return True
    if action == "models":
        p = Path(req["path"]) / "diffusion_models"
        return (
            sorted(x.name for x in p.glob("*.safetensors") if x.is_file())
            if req.get("path")
            else []
        )
    if action not in ACTIONS:
        raise ValueError("未知操作")
    uid = req.get("job") or uuid.uuid4().hex
    if not re.fullmatch("[a-f0-9]{32}", uid):
        raise ValueError("无效任务")
    stop = STATE / (uid + ".stop")
    if action == "validate" and "slider" in req:
        # Read-only header and file checks don't need to take the GPU job lock
        # or create a run directory. The train request always revalidates.
        from slider import dispatch

        try:
            check_stop()
            progress("正在检查滑块素材与底模")
            return dispatch(
                req, defaults(req.get("form") or settings()), None, None, check_stop
            )
        finally:
            stop.unlink(missing_ok=True)
    import msvcrt

    with (STATE / "task.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise ValueError("另一个启动器正在执行任务。") from None
        if action == "workbenchUpdate":
            from updates import Updates

            if any(
                read(f / backend.STATUS_FILE).get("state") in ACTIVE for f in folders()
            ):
                raise ValueError("已有训练任务运行中，请等待结束后再更新。")
            return Updates(notify=progress).request(req)
        saved = None
        if action in ("resume", "forgetPause"):
            folder = continuation.job_folder(STATE, req.get("resumeId"))
            if action == "forgetPause":
                return continuation.forget(folder)
            saved = continuation.lookup(folder)
            req = dict(saved["request"], action="train", resumeId=folder.name, job=uid)
        else:
            folder = STATE / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uid[:8])
            folder.mkdir()
        if any(read(f / backend.STATUS_FILE).get("state") in ACTIVE for f in folders()):
            raise ValueError("已有训练任务运行中，请等待结束后再试。")
        if action == "train" and not req.get("form"):
            req = dict(req, form=settings())
        pause_flag = STATE / (uid + ".pause")
        os.environ.update(
            PYTHONUTF8="1",
            PYTHONIOENCODING="utf-8",
            PYTHONUNBUFFERED="1",
            PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            VIRTUAL_ENV=sys.prefix,
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=str(int(req.get("form", {}).get("gpu_index", 0))),
        )
        progress("正在准备", folder=str(folder))
        try:
            check_stop()
            if action in ("train", "resume"):
                active_session = continuation.Session(folder, req, pause_flag, saved)
            if saved:
                progress(f"正在核对第 {saved['step']} 步的暂停进度", folder=str(folder))
                active_session.validate()
            try:
                if saved and saved["kind"] == "train":
                    result = resume_formal(active_session.target)
                else:
                    result = worker(req, folder)
            except continuation.Paused:
                try:
                    result = active_session.commit()
                except Exception:
                    if not saved and active_session.kind == "train":
                        write(
                            active_session.target / backend.STATUS_FILE,
                            dict(state="failed", stage="pause", exit_code=1),
                        )
                    raise
                # The committed ticket is authoritative even if a secondary
                # history file cannot be written (e.g. disk nearly full).
                try:
                    write(folder / "result.json", result)
                except OSError:
                    pass
                return result
            if saved:
                continuation.close_ticket(folder, saved, "completed")
            write(folder / "result.json", result)
            return result
        except BaseException as exc:
            if saved and active_session:
                if isinstance(exc, Stopped):
                    continuation.close_ticket(folder, saved, "cancelled")
                elif saved["kind"] == "train":
                    write(
                        active_session.target / backend.STATUS_FILE,
                        dict(state="paused", stage="train", step=saved["step"]),
                    )
            try:
                (folder / "error.log").write_text(
                    traceback.format_exc(), encoding="utf8"
                )
            except OSError:
                pass
            raise
        finally:
            active_session = None
            stop.unlink(missing_ok=True)
            pause_flag.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        req = json.loads(sys.stdin.buffer.readline().decode("utf-8-sig"))
        send(result=main(req))
    except BaseException as err:
        send(error=str(err) or type(err).__name__, stopped=isinstance(err, Stopped))
        sys.exit(1)
