"""Desktop configuration, local run discovery, and training process supervision."""

import json
import math
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

if __package__:
    from . import desktop_presets as presets
    from .desktop_process import StageProcess
else:
    import desktop_presets as presets
    from desktop_process import StageProcess

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "frontend" / "desktop_settings.json"
STATUS_FILE = "desktop_status.json"
STOP_FILE = "desktop_stop_request.json"


def request_stop(run_dir: Path) -> None:
    status = read_json(run_dir / STATUS_FILE)
    if status.get("state") not in {"starting", "running", "stopping"}:
        raise ValueError("这个任务已结束或尚未启动。")
    token = status.get("control_token")
    if not token:
        raise ValueError("此任务由旧版启动，不支持按钮停止。新版启动的任务才支持此功能。")
    write_json(run_dir / STOP_FILE, {"control_token": token})


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def build_config(values: dict[str, str]) -> tuple[dict, Path]:
    values = presets.normalized(values)
    name = values["run_name"].strip()
    if (not name or name in {".", ".."} or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or name.endswith((" ", ".")) or len(name) > 100
            or name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1, 10)], *[f"LPT{i}" for i in range(1, 10)]}):
        raise ValueError("运行名称必须是有效的单个文件夹名称，不能包含路径或特殊字符。")
    paths = {}
    for key, label in (("dataset", "图集位置"), ("weights", "模型权重目录")):
        raw = values[key].strip()
        if not raw:
            raise ValueError(f"请选择{label}。")
        path = Path(raw).expanduser()
        path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_dir():
            raise ValueError(f"{label}不存在：{path}")
        paths[key] = path
    tf_name = str(values.get("transformer", "") or "").strip()
    if tf_name:
        tf_path = paths["weights"] / "diffusion_models" / tf_name
        if not tf_path.is_file():
            raise ValueError(f"模型文件不存在：{tf_path}")
    try:
        steps, batch, resolution, dim = (int(values[k]) for k in ("steps", "batch_size", "resolution", "dim"))
        lr, alpha = (float(values[k]) for k in ("lr", "alpha"))
        if min(steps, batch, resolution, dim, lr, alpha) <= 0 or not all(map(math.isfinite, (lr, alpha))):
            raise ValueError
    except ValueError:
        raise ValueError("步数、Batch、分辨率、rank 必须是正整数；学习率和 alpha 必须是有限正数。") from None
    if resolution % 16:
        raise ValueError("目标分辨率必须是 16 的倍数，例如 512、768、1024。")
    choices = {"algorithm": ("lora", "dora", "full"), "precision": ("bf16", "fp16"),
               "memory": ("auto", "balanced", "low", "minimal", "speed"),
               "cache": ("online", "offline", "off"), "caption": ("tags", "nl", "mix_nl"), "variant": ("base", "sft")}
    for key, options in choices.items():
        if values[key] not in options:
            raise ValueError(f"无效选项：{key}")
    output = Path(values.get("output") or ROOT / "runs" / "moss").expanduser()
    output = (ROOT / output).resolve() if not output.is_absolute() else output.resolve()
    run_dir = output / name
    config = {
        "WEIGHTS": str(paths["weights"]), "VARIANT": values["variant"],
        "DATASETS": [{"source": "folder", "path": str(paths["dataset"]), "txt_as": values["caption"]}],
        "CAPTION": {"template": values["caption"], "shuffle": values["caption"] == "tags"},
        "TARGET_AREA": resolution ** 2, "BATCHING": "count", "BATCH_SIZE": batch,
        "ALGO": "lora" if values["algorithm"] == "dora" else values["algorithm"],
        "DORA": values["algorithm"] == "dora", "DIM": dim, "ALPHA": alpha,
        "PRECISION": values["precision"], "LR": lr, "STEPS": steps,
        "MEMORY_PROFILE": values["memory"], "LATENT_CACHE": values["cache"], "TEXT_CACHE": values["cache"],
        "TEXT_ENCODE": {"memory": "ring"}, "VAE_ENCODE": {"memory": "offload"},
        "OUTPUT_DIR": str(output), "RUN_NAME": name, "SAVE_FORMAT": "both",
        "SCHEDULE": {"mode": "cosine", "warmup": min(100, steps // 10), "end": -1},
        "SAVE_EVERY": min(500, steps), "CHECKPOINT_EXPORT": True, "PROGRESS": False,
        "LOG_EVERY": 1, "METRICS_EVERY": 1,
    }
    if tf_name:
        config["TRANSFORMER"] = tf_name
    if values["precision"] == "fp16":
        config.update(FP16_FIX="online", FP16_FIX_KWARGS={"c": 1 / 16})
    presets.apply_advanced(config, values, ROOT)
    return config, run_dir


def write_config(path: Path, config: dict, script: str = "scripts/train/moss.py") -> None:
    path.write_text(f'"""Generated by KohakuMoss desktop UI; drives {script}."""\n' + "\n".join(f"{k} = {v!r}" for k, v in config.items()) + "\n", encoding="utf-8")


def save_config(values: dict[str, str], *, exclusive=False) -> tuple[Path, Path]:
    values = presets.normalized(values)
    config, run_dir = build_config(values)
    allowed = {"config.py", "config.json", "cache_latents.py", "cache_text.py", "desktop_pipeline.json", STATUS_FILE}
    if run_dir.exists():
        state = read_json(run_dir / STATUS_FILE).get("state")
        if state != "draft" or any(p.name not in allowed for p in run_dir.iterdir()):
            raise ValueError("这个运行名称已被使用，请换一个名称以保留原有训练结果。")
    run_dir.mkdir(parents=True, exist_ok=not exclusive)
    config_path = run_dir / "config.py"
    write_config(config_path, config)
    latent, text = presets.cache_configs(config, values)
    write_config(run_dir / "cache_latents.py", latent, "scripts/data/cache_latents.py")
    write_config(run_dir / "cache_text.py", text, "scripts/data/cache_text.py")
    write_json(run_dir / "desktop_pipeline.json", {"build_cache": values["cache_action"] == "build", "gpu_index": int(values["gpu_index"])})
    write_json(run_dir / "config.json", config)
    write_json(run_dir / STATUS_FILE, {"state": "draft"})
    settings = read_json(SETTINGS)
    if not exclusive:
        settings["form"] = values
    settings["outputs"] = sorted(set(settings.get("outputs", [])) | {str(run_dir.parent)})
    write_json(SETTINGS, settings)
    return config_path, run_dir


def run_directories() -> list[Path]:
    roots = {ROOT / "runs" / "moss", *[Path(p) for p in read_json(SETTINGS).get("outputs", [])]}
    paths = set()
    for root in roots:
        try:
            paths.update(p.resolve() for p in root.iterdir() if p.is_dir())
        except OSError:
            continue
    return sorted(paths)


def training_python() -> Path:
    local = ROOT / ".venv" / "Scripts" / "python.exe"
    if local.is_file():
        return local
    current = Path(sys.executable)
    console = current.with_name("python.exe")
    return console if console.is_file() else current


def training_command(config_path: Path, script: str = "scripts/train/moss.py") -> list[str]:
    return [str(training_python()), "-u", "-c", "from kohakuengine.cli import main; main()",
            "run", str(ROOT / script), "--config", str(config_path)]


def pipeline_commands(config_path: Path) -> list[tuple[str, list[str]]]:
    run_dir = config_path.parent
    plan = read_json(run_dir / "desktop_pipeline.json")
    stages = [("validate", [str(training_python()), "-u", "-m", "kohakumoss.cli.config.main", "check", str(config_path)])]
    if plan.get("build_cache"):
        stages[0][1].extend(str(run_dir / f"{stage}.py") for stage in ("cache_latents", "cache_text"))
        stages.extend((stage, training_command(run_dir / f"{stage}.py", f"scripts/data/{stage}.py")) for stage in ("cache_latents", "cache_text"))
    stages.append(("train", training_command(config_path)))
    return stages


def supervise(config_path: Path) -> int:
    run_dir = config_path.parent
    status_path = run_dir / STATUS_FILE
    code = 1
    stage = "validate"
    token = uuid.uuid4().hex
    cancelled = False
    def stop_requested():
        return read_json(run_dir / STOP_FILE).get("control_token") == token

    with (run_dir / "desktop_training.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            write_json(status_path, {"state": "starting", "control_token": token})
            env = os.environ.copy()
            env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            interpreter = training_python()
            env["PATH"] = str(interpreter.parent) + os.pathsep + env.get("PATH", "")
            if (interpreter.parent.parent / "pyvenv.cfg").is_file():
                env["VIRTUAL_ENV"] = str(interpreter.parent.parent)
            plan = read_json(run_dir / "desktop_pipeline.json")
            if "gpu_index" in plan:
                env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(plan["gpu_index"]))
            for stage, command in pipeline_commands(config_path):
                if stop_requested():
                    cancelled = True
                    break
                log.write(f"\n=== {stage} ===\n")
                log.flush()
                code = 1
                process = StageProcess(command, ROOT, log, env)
                try:
                    write_json(status_path, {"state": "running", "stage": stage, "pid": process.pid, "control_token": token})
                    while True:
                        if stop_requested():
                            write_json(status_path, {"state": "stopping", "stage": stage, "control_token": token})
                            log.write("Stop requested: terminating this stage and its child processes.\n")
                            process.stop()
                            cancelled = True
                            break
                        try:
                            code = process.wait(timeout=0.25)
                            break
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    process.close()
                if cancelled or stop_requested():
                    cancelled = True
                    break
                log.write(f"=== {stage}: exit {code} ===\n")
                if code:
                    break
        except Exception as exc:
            code = 1
            log.write(f"Training launch failed: {exc}\n")
        finally:
            if cancelled:
                code = 130
                log.write("Cancelled by user. Existing files retained; no later stage will run.\n")
            write_json(status_path, {"state": "cancelled" if cancelled else "completed" if code == 0 else "failed", "exit_code": code, "stage": stage})
    return code


if __name__ == "__main__":
    raise SystemExit(supervise(Path(sys.argv[1]).resolve()))
