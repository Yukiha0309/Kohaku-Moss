"""Read-only DiT metadata, weight-stream plans and a single-GPU planning estimate."""

import json
import math
import queue
import re
import subprocess
import threading
import tkinter as tk
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
# Named defaults from kohakumoss.memory.profiles. Auto is resolved at launch.
DEFAULTS = {"balanced": 16, "low": 4, "minimal": 2}
LAYER = re.compile(r"^(?:(?:model\.)?diffusion_model\.|transformer\.)?layers\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class Model:
    depth: int
    dim: int
    ffn: int
    stored: str
    name: str


def model_files(weights, choice, variant, full):
    """Match the desktop's ComfyUI selection and the trainer's HF directory order."""
    if not weights:
        return []
    root = ROOT / Path(weights).expanduser()
    if choice:
        file = Path(choice)
        if not file.is_absolute():
            file = root / "diffusion_models" / file
        return [file] if file.is_file() else []
    if root.is_file():
        return [root]
    for base in (root / variant, root / "base", root):
        files = sorted((base / "transformer").glob("*.safetensors"))
        if files:
            return files
    kinds = ("bf16", "int8_convrot") if full else ("int8_convrot", "bf16")
    for kind in kinds:
        file = root / "diffusion_models" / f"moss_image_{variant}_{kind}.safetensors"
        if file.is_file():
            return [file]
    return []


@lru_cache(maxsize=12)
def read_headers(signature):
    # Only the little-endian header length and JSON. No torch, pickle, or weight bytes.
    indices = set()
    dim = ffn = 0
    stored = ""
    for file, size, _ in signature:
        with file.open("rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            if not 2 <= length <= min(size - 8, 32 * 1024**2):
                raise ValueError("bad header size")
            header = json.loads(handle.read(length))
        for key, spec in header.items():
            match = LAYER.match(key)
            if not match:
                continue
            i, part = int(match[1]), match[2]
            if part == "proj.ffn_down.weight":
                indices.add(i)
                if i == 0:
                    dim, ffn = map(int, spec["shape"])
                    stored = spec["dtype"]
    if not indices or min(indices) != 0 or max(indices) != len(indices)-1 or min(dim, ffn) < 1:
        raise ValueError("missing or non-contiguous MOSS layers")
    name = signature[0][0].name if len(signature) == 1 else f"HF · {len(signature)} 个分片"
    return Model(len(indices), dim, ffn, stored, name)


def detect(weights, choice, variant, full):
    files = model_files(weights, choice, variant, full)
    if not files:
        return None
    signature = []
    for file in files:
        stat = file.stat()
        signature.append((file, stat.st_size, stat.st_mtime_ns))
    return read_headers(tuple(signature))


def gpu_info(index):
    try:
        gpu = int(index)
        if gpu < 0:
            return None
        result = subprocess.run(
            ["nvidia-smi", f"--id={gpu}", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"], timeout=4, check=True, capture_output=True,
            text=True, errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        name, mib = result.stdout.strip().rsplit(",", 1)
        return name.strip(), int(mib) * 1024**2
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def manual(v):
    return v["stream_override"] == "ring" or (
        v["stream_override"] == "balanced_ring" and v["memory"] == "balanced")


def describe(depth, stream, requested):
    """Mirror WeightStream.__init__. Swap retains no frozen blocks."""
    if stream == "off":
        return f"全部常驻 {depth}/{depth} 块（100%）", depth, 0
    if stream not in ("ring", "swap") or requested is None:
        return f"共 {depth} 块 · 启动时自动分配槽位", 0, 0
    slots = min(requested, depth)
    kept = 0 if stream == "swap" else (depth if slots == depth else slots - 2)
    rotating = slots - kept
    text = f"GPU 槽位 {slots}/{depth}（{slots/depth:.1%}） · 固定常驻 {kept} 块 · 轮换 {rotating} 槽"
    return text, kept, rotating


def memory_estimate(model, v, total, caption):
    """Approximation of memory/estimate.py for desktop profiles, without loading torch.

    Budget 80% of physical VRAM. Model training only, not encoder or sampler peaks.
    Use the configured per-step upper bound and the longest estimated caption.
    """
    n, d, f = model.depth, model.dim, model.ffn
    profile = v["memory"]
    if profile == "auto":
        profile = "balanced"  # reference only, never write the plan
    if v["cache"] != "offline":
        return "在线编码的显存开销不确定，暂不推荐槽位。"
    full = v["algorithm"] == "full"
    precision = v["base_precision"]
    if full and precision != "compute":
        return "全量微调需选择 compute 精度。"
    if precision == "auto":
        precision = {"I8": "int8", "F8_E4M3": "fp8", "F8_E4M3FN": "fp8",
                     "F16": "compute", "BF16": "compute", "F32": "compute"}.get(model.stored)
    if not precision:
        return "未识别权重精度，暂不推荐槽位。"
    wb = {"compute": 2, "mxfp8": 1+1/32}.get(precision, 1)
    area = int(v["target_area"]) if v["target_area"] else int(v["resolution"])**2
    img = max(1, area//256)
    budget = int(v["max_tokens"])
    if area < 256 or budget < 2:
        raise ValueError()
    if v["batching"] == "count":
        batch = int(v["batch_size"])
        if batch < 1:
            raise ValueError()
        tokens = min(img + caption, budget) * batch
        text = min(caption, budget - 1) * batch
    else:
        tokens = budget
        text = math.ceil(tokens * caption / (img + caption))

    # MOSS joint blocks, two text-refiner blocks, projections and modulation.
    block = 4*d*d + 3*d*f + 2*d + 256
    rest = 2*(block + 5*d + 2*f) + 9*d*d + (4096+512+13)*d
    light = profile in ("low", "minimal")
    state = {"adamw16": 4, "adamw8bit": 2, "adamw8bit_kernel": 2, "prodigy": 16}.get(v["optimizer"], 8)
    fixed = 0.25*GIB + rest * ((2 if v["optimizer"] == "adamw16" else 4) if full else wb)
    if full:
        # Swap gradients, optimizer staging, largest on-device parameter.
        largest = max(6*d*d, 4096*d)
        fixed += block * 2 + 3 * block * (18 if light else 6)
        fixed += 48*largest if light else (n*block + rest)*state
        if profile == "minimal":
            fixed += 12*largest
    else:
        rank = int(v["dim"])
        if rank < 1:
            raise ValueError()
        # Fused QKV, output, FFN up/gate and down, plus optional text refiner.
        params = (n + 2*int(v["train_text_refiner"] == "True")) * rank * (8*d + 3*f)
        fixed += params * (4 + (0 if profile == "minimal" else 4) + (0 if light else state))
    activation = 12*d + 3*f
    saved = n*activation if profile == "speed" else ((2 if light else n)*d + activation)
    fixed += 2 * (tokens*(saved + 4*d) + text*2*activation) + max(0, tokens-text)*512
    if precision != "compute":
        fixed += 2*(block + 4*f*d)
        if precision in ("fp8_compute", "mxfp8"):
            fixed += tokens*2*f
    remaining = (total*0.80 - 0.88*GIB)/1.12 - fixed
    limit = min(n, math.floor(remaining/(block*wb)))
    slots = int(v["stream_resident"]) if manual(v) else DEFAULTS.get(profile, n)
    usage = (fixed + min(n, max(2, slots))*block*wb)*1.12 + 0.88*GIB
    return limit, usage


def recommend(model, v, total, caption):
    estimate = memory_estimate(model, v, total, caption)
    if isinstance(estimate, str):
        return estimate
    limit, usage = estimate
    risk = "预计超出显存" if usage > total else "余量偏低" if usage > total*.8 else "已留余量"
    basis = "按 balanced 参考" if v["memory"] == "auto" else "训练显存估算"
    result = f"建议起点 {limit} 槽" if limit >= 2 else "余量不足，建议减小每步负载"
    if v["memory"] == "speed" and not manual(v):
        result = "speed 默认全部常驻"
    return f"{basis} {usage/GIB:.2f} GiB · {risk} · {result}（预留 20%，未计采样及其他程序）"


def _inspect(out, args, gpu_id, cached):
    try:
        model = detect(*args)
        error = "" if model else ("未找到对应模型，请检查权重目录和文件名。" if args[0] else "选择模型权重目录后自动检测主干块数。")
    except (OSError, TypeError, ValueError, AttributeError, KeyError, RuntimeError, OverflowError, IndexError):
        model, error = None, "无法识别 MOSS 权重文件头，请检查文件或分片是否完整。"
    gpu = cached or (gpu_info(gpu_id) if gpu_id is not None else None)
    out.put((model, error, gpu))


class ResidencyPanel(tk.Frame):
    """Setup and overview share the same slot interpretation. No training controls."""

    def __init__(self, parent, colors, variables=None, entry=None):
        self.c = colors
        bg = colors["field"] if variables else colors["surface"]
        super().__init__(parent, bg=bg, padx=10 if variables else 0, pady=6 if variables else 0)
        self.vars, self.entry = variables, entry
        self.closed = False
        self.pending = self.signature = self.gpu = self.model = self.gpu_id = None
        self.error = ""
        self.caption = 4096
        self.traces = []
        self.columnconfigure(0, weight=1)
        self.heading = tk.Label(self, bg=bg, fg=colors["purple"], anchor="w", justify="left",
                                font=("Microsoft YaHei UI", 9, "bold"), wraplength=650)
        self.heading.grid(row=0, column=0, sticky="ew")
        if not variables:
            self.heading.configure(fg=colors["ink"])
            return
        tk.Button(self, text="重新检测", command=self.refresh, cursor="hand2", bd=0,
                  font=("Microsoft YaHei UI", 8), bg=bg, fg=colors["purple"],
                  activebackground=colors["purple_soft"]).grid(row=0, column=1)
        self.bar = tk.Canvas(self, width=1, height=7, bg=bg, highlightthickness=0)
        self.bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=4)
        self.info = tk.Label(self, bg=bg, fg=colors["ink"], font=("Microsoft YaHei UI", 9),
                             anchor="w", justify="left", wraplength=620)
        self.info.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.bind("<Configure>", self._resize)
        keys = ("weights", "transformer", "variant", "algorithm", "gpu_index", "memory",
                "stream_override", "stream_resident", "base_precision", "dim", "optimizer",
                "cache", "train_text_refiner", "batching", "batch_size", "max_tokens",
                "target_area", "resolution")
        self.traces = [(variables[k], variables[k].trace_add("write", self.update_form)) for k in keys]
        self.update_form()

    def _resize(self, event):
        if self.closed:
            return
        self.heading.configure(wraplength=max(160, event.width-110))
        self.info.configure(wraplength=max(160, event.width-28))
        self.render()

    def set_caption(self, value):
        if self.caption != value:
            self.caption = value
            self.render()

    def refresh(self):
        read_headers.cache_clear()
        self.signature = self.gpu = None
        self.update_form()

    def destroy(self):
        self.closed = True
        if self.pending:
            self.after_cancel(self.pending)
        for var, name in self.traces:
            var.trace_remove("write", name)
        self.traces.clear()
        self.vars = self.entry = None
        super().destroy()

    def update_form(self, *_):
        self.v = v = {k: var.get().strip() for k, var in self.vars.items()}
        self.entry.configure(state="normal" if manual(v) else "disabled",
                             disabledbackground=self.c["disabled"], disabledforeground=self.c["disabled_text"])
        self._request((v["weights"], v["transformer"], v["variant"], v["algorithm"] == "full"), v["gpu_index"])

    def _request(self, args, gpu_id):
        signature = (args, gpu_id)
        if self.signature != signature:
            if self.pending:
                self.after_cancel(self.pending)
            self.signature = signature
            self.model = None
            self.error = "正在读取模型信息…"
            if self.gpu_id != gpu_id:
                self.gpu = None
            self.gpu_id = gpu_id
            self.pending = self.after(220, self._start, args, gpu_id)
        self.render()

    def _start(self, args, gpu_id):
        out = queue.SimpleQueue()
        threading.Thread(target=_inspect, args=(out, args, gpu_id, self.gpu),
                         daemon=True).start()
        self._poll(out)

    def _poll(self, out):
        try:
            self.model, self.error, self.gpu = out.get_nowait()
        except queue.Empty:
            self.pending = self.after(50, self._poll, out)
            return
        self.pending = None
        self.render()

    on_render=None
    split=None
    advice=""
    def render(self):
        self.split=None
        self.advice=""
        self._render_values()
        if self.on_render and not self.closed:self.on_render()

    def _render_values(self):
        if self.closed:
            return
        if self.vars is None:
            self._show_run()
            return
        v, model = self.v, self.model
        self.bar.delete("all")
        gpu = f"{self.gpu[0]} · {self.gpu[1]/GIB:.1f} GiB" if self.gpu else "未检测到所选 GPU 的显存"
        if not model:
            self.heading.configure(text=self.error, fg=self.c["muted"])
            self.info.configure(text=gpu if not self.pending else "")
            return
        requested = DEFAULTS.get(v["memory"])
        warning = ""
        if manual(v):
            try:
                requested = int(v["stream_resident"])
                if requested < 2:
                    raise ValueError()
            except ValueError:
                self.heading.configure(text=f"共 {model.depth} 块 · GPU 驻留槽位须填写 ≥ 2 的整数", fg=self.c["red"])
                self.info.configure(text=model.name)
                return
            if requested > model.depth:
                warning = f"输入 {requested} 已超过总块数，训练器最多使用 {model.depth} 槽。"
        stream = "swap" if v["algorithm"] == "full" else "ring"
        if not manual(v) and v["memory"] == "speed":
            stream = "off"
        summary, kept, rotating = describe(model.depth, stream, requested)
        self.split=model.depth,kept,rotating
        origin = "手动" if manual(v) else v["memory"] + " 策略"
        self.heading.configure(text=f"{origin} · {summary}", fg=self.c["red" if warning else "purple"])
        width = max(1, self.winfo_width()-20)
        for i in range(min(512, model.depth)):
            step = width / min(512, model.depth)
            pos = i * model.depth / min(512, model.depth)
            color = "purple" if pos < kept else "orange" if pos < kept+rotating else "line"
            self.bar.create_rectangle(i*step, 0, (i+1)*step - (2 if step > 4 else 0), 7,
                                      fill=self.c[color], outline="")
        lines = [f"{model.name} · {gpu}"]
        if self.gpu:
            try:
                lines.append(recommend(model, v, self.gpu[1], self.caption))
            except (ValueError, OverflowError, ZeroDivisionError):
                lines.append("请检查组批、分辨率及 rank 参数。")
        self.advice=warning+" ".join(lines[1:])
        if warning:
            lines.insert(0, warning)
        self.info.configure(text="\n".join(lines))

    def update_run(self, run):
        if not run:
            if self.pending:
                self.after_cancel(self.pending)
                self.pending = None
            self.signature = None
            self.heading.configure(text="")
            return
        cfg = run.config
        self.plan = run_plan(run)
        args = (cfg.get("WEIGHTS") or "", cfg.get("TRANSFORMER") or "",
                cfg.get("VARIANT") or "base", cfg.get("ALGO") == "full")
        self._request(args, None)

    def _show_run(self):
        source, stream, slots = self.plan
        if self.model:
            detail = describe(self.model.depth, stream, slots)[0]
        elif slots is not None:
            detail = f"GPU 槽位 {slots} · {self.error}"
        else:
            detail = self.error
        self.heading.configure(text=f"{source} · {detail}")


@lru_cache(maxsize=32)
def logged_plan(path, inode):
    with path.open("rb") as f:
        data = f.read(2_000_000).decode("utf-8", errors="replace")
    plans = re.findall(r"training memory plan:[^\n]*\n((?:[ \t]+[^\n]*\n)+)", data)
    if not plans:
        raise LookupError()
    fields = dict(re.findall(r"(?m)^\s*(stream|stream_resident)\s+(\w+)", plans[-1]))
    if "defaults hidden" not in plans[-1] and "stream_resident" not in fields:
        raise LookupError()
    mode = fields.get("stream", "off")
    count = int(fields["stream_resident"]) if "stream_resident" in fields else None
    return "训练日志", mode, count


def run_plan(run):
    path = run.path / "desktop_training.log"
    try:
        return logged_plan(path, path.stat().st_ino)
    except (OSError, LookupError, ValueError):
        pass
    cfg = run.config
    overrides = cfg.get("MEMORY_OVERRIDES") or {}
    profile = cfg.get("MEMORY_PROFILE")
    slots = overrides.get("stream_resident", cfg.get("STREAM_RESIDENT") or DEFAULTS.get(profile))
    stream = overrides.get("stream") or cfg.get("STREAM")
    if stream is None:
        stream = "off" if profile == "speed" else "ring"
    if stream == "ring" and cfg.get("ALGO") == "full":
        stream = "swap"
    return "配置推算", stream, slots if isinstance(slots, int) and slots >= 2 else None
