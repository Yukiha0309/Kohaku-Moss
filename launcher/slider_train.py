"""One signed, standard LoRA trained on both sides of a MOSS concept axis.

The text objective distils conditional velocities on a neutral Euler trajectory.
Image pairs share a caption, time and noise. A neutral image, when supplied,
also gives an aligned displacement target. Joint training uses the same noise
and time for image and text targets. Optional preservation prompts follow a
separate frozen trajectory. All losses update a single signed adapter.
"""

import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from slider import FORMAT, SIDES, projections, stamp
from slider_pause import pause_if_requested, restore_if_requested
from torch import nn
from torch.nn import functional as F


def checked(tensor, label):
    if not tensor.numel() or not torch.isfinite(tensor).all():
        raise ValueError(f"{label} 为空或包含无效数值。")
    return tensor


def frame_grid(row, size):
    # Same normalized field of view for all the variants in a group.
    aspect = row.get("width", 1) / row.get("height", 1)
    return round(size / 16 / math.sqrt(aspect)), round(size / 16 * math.sqrt(aspect))


def pixels(path, hw):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB").resize(
            (hw[1] * 16, hw[0] * 16), Image.Resampling.LANCZOS
        )
        data = torch.from_numpy(np.asarray(image).copy())
    return data.permute(2, 0, 1).unsqueeze(0).float().div_(127.5).sub_(1)


def prompt_index(plan):
    """One cache per unique prompt, including anchors shared between steps."""
    prompts = {}

    def index(text):
        return prompts.setdefault(text, len(prompts))

    names = ("caption", *SIDES) if plan["mode"] != "pairs" else ("caption",)
    entries = [{k: index(row[k]) for k in names} for row in plan["rows"]]
    anchors = [index(text) for text in plan.get("anchors", ())]
    return list(prompts), entries, anchors


def encode_text(plan, cache):
    from kohakumoss.encoders.text.factory import text_encoder

    items, entries, anchors = prompt_index(plan)
    (cache / "text.json").write_text(json.dumps(entries), encoding="utf-8")
    (cache / "anchors.json").write_text(json.dumps(anchors), encoding="utf-8")
    print(
        f"正在编码 {len(items)} 条去重文本 · {Path(plan['encoder']).name}", flush=True
    )
    encoder = text_encoder(
        plan["encoder"],
        dtype="bf16",
        plan={"batch": 3, "max_tokens": 4096, "memory": "auto"},
    )
    for start in range(0, len(items), 3):
        chunk = items[start : start + 3]
        for num, tensor in zip(
            range(start, start + len(chunk)), encoder(chunk), strict=True
        ):
            text = checked(tensor.cpu().bfloat16(), "文本特征")
            if text.ndim != 2 or text.shape[1] != 4096:
                raise ValueError("文本编码器与 MOSS 的 4096 维特征不匹配。")
            save_file(
                {"text": text.contiguous()},
                cache / f"text-{num}.safetensors",
            )
        print(f"文本 {min(start + 3, len(items))} / {len(items)}", flush=True)


@torch.no_grad()
def encode_pairs(plan, cache):
    from kohakumoss.encoders.vae import FluxVae

    vae = FluxVae.from_pretrained(plan["vae"], "cuda", torch.bfloat16, mode="mode")
    for i, row in enumerate(plan["rows"]):
        hw = frame_grid(row, plan["size"])
        data = {}
        for key, path in row["files"].items():
            if tuple(row["stamps"][key]) != stamp(path):
                raise ValueError(f"素材在训练期间发生变化，请重新检查 {path}。")
            x = pixels(path, hw).cuda()
            z = vae.encode(x).flatten(2).transpose(1, 2)[0].cpu().float().contiguous()
            if tuple(z.shape) != (math.prod(hw), 128):
                raise ValueError("VAE 输出形状不符合 MOSS 的 128 通道、16 倍缩放。")
            data[key] = checked(z, "图像特征")
        if torch.equal(data["negative"], data["positive"]):
            raise ValueError(f"配对组 {row['group']} 两端编码相同，请检查原图。")
        save_file(data, cache / f"pair-{i}.safetensors")
        print(
            f"配对 {i + 1} / {len(plan['rows'])} · {hw[1] * 16} × {hw[0] * 16}",
            flush=True,
        )


class ConceptAxis:
    """One FP32 parameter pair per projection, shared by both signs.

    MOSS packs [image, text] for each sample. Student samples have identical
    lengths. Keep the signs alive through gradient-checkpoint recomputation.
    The unmodified teacher runs with the hooks disabled.
    """

    def __init__(self, model, targets, rank, seed, device):
        self.handles = []
        self.rank = rank
        self.weights = {}
        self.scale = None
        self.signs = torch.tensor([-1.0, 1.0], device=device, dtype=torch.float32)
        g = torch.Generator(device=device).manual_seed(seed)
        for path in targets:
            mod = model.get_submodule(path)
            down = nn.Parameter(
                torch.randn(
                    (rank, mod.in_features),
                    device=device,
                    dtype=torch.float32,
                    generator=g,
                )
                / math.sqrt(mod.in_features)
            )
            up = nn.Parameter(
                torch.zeros(
                    (mod.out_features, rank), device=device, dtype=torch.float32
                )
            )
            self.weights[path] = (down, up)
            self.handles.append(mod.register_forward_hook(self._hook(path)))

    def _hook(self, path):
        def adapt(module, args, result):
            if self.scale is None:
                return result
            x = args[0]
            if x.ndim != 2 or x.shape[0] != self.scale.shape[0]:
                raise RuntimeError(f"滑块训练序列边界不匹配 · {path}")
            down, up = self.weights[path]
            h = F.linear(x, down.to(x.dtype))
            delta = F.linear(h, up.to(x.dtype))
            if delta.shape != result.shape:
                raise RuntimeError(f"滑块投影形状不匹配 · {path}")
            # Apply the signed coefficient exactly once, after B(A(x)).
            return torch.addcmul(result.float(), delta.float(), self.scale).to(
                result.dtype
            )

        return adapt

    def enable(self, sides, tokens, strength=1.0):
        # A packed update is always [negative, positive]. Under memory pressure
        # the same two samples are processed one at a time, in the same order.
        sides = tuple(sides)
        if sides not in (SIDES, SIDES[:1], SIDES[1:]) or tokens < 1:
            raise ValueError("滑块样本方向或长度无效。")
        if not 0 <= strength <= 1:
            raise ValueError("滑块训练幅度应在 0 到 1 之间。")
        if strength == 0:
            self.disable()
            return
        start = SIDES.index(sides[0])
        scales = self.signs[start : start + len(sides)] * strength
        self.scale = scales.repeat_interleave(tokens).view(-1, 1)

    def disable(self):
        self.scale = None

    def params(self):
        return [p for pair in self.weights.values() for p in pair]

    def close(self):
        self.disable()
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def tensors(self):
        result = {}
        for path, (down, up) in self.weights.items():
            key = "diffusion_model." + path
            for name, p in (("down", down), ("up", up)):
                result[f"{key}.lora_{name}.weight"] = checked(
                    p.detach().cpu().bfloat16(), path
                ).contiguous()
            result[key + ".alpha"] = torch.tensor(float(self.rank))
        return result


def symmetric_targets(base, difference, strength):
    """Project endpoint targets onto base ± d by least squares."""
    half = difference * (0.5 * strength)
    return torch.stack((base - half, base + half))


def teacher_targets(pred, strength):
    """Remove changes common to the two prompts at identical x,t."""
    return symmetric_targets(pred[0], pred[2] - pred[1], strength)


def image_targets(ends, eps, sigma):
    """Shared noise and time. Both targets match kohakumoss.diffusion.objective.flow."""
    velocity = eps.unsqueeze(0) - ends
    return ends + sigma * velocity, velocity


def displacement_targets(ends, velocity, sigma, strength):
    """At the same noisy neutral image, x0_hat=x-t*v, hence a minus sign."""
    if not 0.35 <= sigma <= 1.0:
        raise ValueError("对齐图像位移目标的噪声时间过小或越界。")
    return symmetric_targets(velocity, (ends[0] - ends[1]) / sigma, strength)


def predict(model, x, conditions, hw, sigma):
    from kohakumoss.types.seqinfo import build_seqinfo

    seq = build_seqinfo(
        torch.tensor([hw] * len(conditions)), torch.tensor([len(t) for t in conditions])
    ).to(x.device)
    sigmas = torch.full((len(conditions),), float(sigma), device=x.device)
    out = model(x.flatten(0, 1), torch.cat(conditions), sigmas, seq)
    return out.reshape_as(x).float()


def memory_choice(plan, free):
    """Reserve for embeddings, transient workspaces, fp32 Adam and activations.

    A budget, not a fit guarantee. With large packed sequences process each
    branch separately to avoid doubling the saved activations.
    """
    gib = 2**30
    optim = plan["params"] * 20
    serial = free < 8.5 * gib or plan["size"] > 768
    # Reserve space for non-block parameters and one or two activation streams.
    reserve = (
        2.6 * gib + optim + (1.25 if serial else 2.2) * gib * (plan["size"] / 768) ** 2
    )
    block = (236 if plan["precision"] == "BF16" else 126) * 2**20
    slots = min(42, max(2, int((free - reserve) / block)))
    return slots, serial


def net(plan):
    from kohakumoss.memory.apply import apply_to_backbone
    from kohakumoss.model.io.load import load_backbone
    from kohakumoss.model.opset import OpSet
    from kohakumoss.types.plans import MemoryPlan

    slots, serial = memory_choice(plan, torch.cuda.mem_get_info()[0])
    dtype = torch.bfloat16
    print(
        f"加载 {plan['precision']} 底模 · {slots}/42 层驻留预算 · "
        + ("正负分批反传" if serial else "正负同批反传"),
        flush=True,
    )
    m, report = load_backbone(plan["model"], device="cpu", dtype=dtype)
    if (
        not report.ok
        or len(m.layers) != 42
        or getattr(m, "fp16_fix", None) == "weights"
    ):
        raise ValueError("滑块训练需未折叠的 MOSS-Image 底模。")
    m.eval().requires_grad_(False)
    policy = MemoryPlan(
        base_precision="auto",
        checkpoint="block",
        stream="off" if slots == 42 else "ring",
        stream_resident=slots,
        pinned=True,
    )
    engines = apply_to_backbone(
        m, policy, "cuda", dtype, training=True, trainable_base=False
    )
    m.rope.to("cuda")
    # A fused base+epilogue that reads .weight directly would skip adapter hooks.
    ops = OpSet.resolve("cuda", dtype)
    ops.fused = {}
    m.bind_ops(ops)
    return m, engines, serial, slots


def schedule(count, steps, seed):
    rng = random.Random(seed)
    order = list(range(count))
    for step in range(steps):
        if step % count == 0:
            rng.shuffle(order)
        yield order[step % count], step // count


def text_strength(visit, trajectory):
    # For lengths divisible by 3, a flat 1,1,0.5 cycle would permanently
    # bind some timesteps to half strength. Rotate by one after each path.
    phase = visit // trajectory if trajectory % 3 == 0 else 0
    return 0.5 if (visit + phase) % 3 == 2 else 1.0


@dataclass(frozen=True)
class Objective:
    name: str
    target: torch.Tensor
    coefficient: float


@dataclass(frozen=True)
class Sample:
    state: torch.Tensor
    caption: torch.Tensor
    hw: tuple[int, int]
    sigma: float
    strength: float
    goals: tuple[Objective, ...]


def validate_conditions(i, tx):
    if any(
        torch.equal(tx[a], tx[b])
        for a, b in (
            ("negative", "positive"),
            ("caption", "negative"),
            ("caption", "positive"),
        )
    ):
        raise ValueError(
            f"第 {i + 1} 个场景存在编码后完全相同的条件，请缩短场景或区分两端。"
        )


def coefficients(plan, row):
    """Loss weights, independent of the signed LoRA coefficient."""
    weight = row.get("weight", 1.0)
    percent = plan["text_percent"]
    return weight * percent / 100, weight * (100 - percent) / 100


class Examples:
    def __init__(self, plan, cache, model, serial):
        self.plan = plan
        self.cache = cache
        self.model = model
        self.serial = serial
        self.index = json.loads((cache / "text.json").read_text(encoding="utf-8"))
        self.noise = torch.Generator("cuda").manual_seed(plan["seed"])
        self.rng = random.Random(plan["seed"] + 1)
        self.states = {}
        self.anchor_index = []
        if plan["anchors"]:
            self.anchor_index = json.loads(
                (cache / "anchors.json").read_text(encoding="utf-8")
            )
            if len(self.anchor_index) != len(plan["anchors"]):
                raise ValueError("锚点编码数量与训练计划不一致。")
            # A preservation prompt must not change the noise or order of training data.
            self.anchor_noise = torch.Generator("cuda").manual_seed(
                plan["seed"] ^ 0xA1C00
            )
            self.anchor_order = schedule(
                len(self.anchor_index), plan["steps"], plan["seed"] ^ 0xC0FFEE
            )

    def embedding(self, num):
        return load_file(self.cache / f"text-{num}.safetensors")["text"].cuda()

    def sample(self, hw):
        return torch.randn((math.prod(hw), 128), device="cuda", generator=self.noise)

    @torch.no_grad()
    def next(self, i, visit):
        row = self.plan["rows"][i]
        hw = frame_grid(row, self.plan["size"])
        tx = {k: self.embedding(num) for k, num in self.index[i].items()}
        text_weight, image_weight = coefficients(self.plan, row)
        if self.plan["mode"] == "text":
            state, target, sigma, amp = self.text(i, visit, tx, hw)
            return "text", [
                Sample(
                    state,
                    tx["caption"],
                    hw,
                    sigma,
                    amp,
                    (Objective("text", target, text_weight),),
                )
            ]
        if text_weight and not visit:
            validate_conditions(i, tx)
        return self.images(i, visit, tx, hw, text_weight, image_weight)

    def teacher(self, x, tx, hw, sigma):
        conditions = [tx["caption"], tx["negative"], tx["positive"]]
        if self.serial:
            return torch.cat(
                [predict(self.model, x[None], [t], hw, sigma) for t in conditions]
            )
        return predict(self.model, x[None].expand(3, -1, -1), conditions, hw, sigma)

    def text(self, i, visit, tx, hw):
        if not visit:
            validate_conditions(i, tx)
        n = self.plan["trajectory"]
        point = visit % n
        sigma = 1.0 - point / n
        x = self.sample(hw) if point == 0 else self.states.pop(i).cuda()
        pred = self.teacher(x, tx, hw, sigma)
        if point < n - 1:
            self.states[i] = (x - pred[0] / n).cpu()
        strength = text_strength(visit, n)
        return (
            x[None].expand(2, -1, -1),
            teacher_targets(pred, strength),
            sigma,
            strength,
        )

    def images(self, i, visit, tx, hw, text_weight, image_weight):
        pair = load_file(self.cache / f"pair-{i}.safetensors")
        ends = torch.stack([pair[k] for k in SIDES]).cuda()
        eps = self.sample(hw)
        caption = tx["caption"]
        if "neutral" in pair and visit % 2 == 1:
            sigma = self.rng.uniform(0.35, 0.95)
            ref = pair["neutral"].cuda()
            x = ref + sigma * (eps - ref)
            strength = 1.0 if visit % 4 == 1 else 0.5
            # Both targets are defined at the very same reference. Share the
            # neutral teacher and the student's forward/backward computation.
            if text_weight:
                pred = self.teacher(x, tx, hw, sigma)
                velocity = pred[0]
            else:
                velocity = predict(self.model, x[None], [caption], hw, sigma)[0]
            target = displacement_targets(ends, velocity, sigma, strength)
            goals = (Objective("image", target, image_weight),)
            if text_weight:
                goals += (
                    Objective("text", teacher_targets(pred, strength), text_weight),
                )
            sample = Sample(
                x[None].expand(2, -1, -1), caption, hw, sigma, strength, goals
            )
            return ("joint_aligned" if text_weight else "aligned"), [sample]

        sigma = self.rng.uniform(0.05, 0.98)
        x, target = image_targets(ends, eps, sigma)
        samples = [
            Sample(
                x, caption, hw, sigma, 1.0, (Objective("image", target, image_weight),)
            )
        ]
        if text_weight:
            # With shared eps and sigma, averaging the two noisy latents exactly
            # preserves the noise. Evaluate all three prompts at that ONE state.
            mid = x.mean(dim=0)
            target = teacher_targets(self.teacher(mid, tx, hw, sigma), 1.0)
            samples.append(
                Sample(
                    mid[None].expand(2, -1, -1),
                    caption,
                    hw,
                    sigma,
                    1.0,
                    (Objective("text", target, text_weight),),
                )
            )
        return ("joint_flow" if text_weight else "flow"), samples

    @torch.no_grad()
    def anchor(self):
        """Match the frozen model at both signs on an unrelated prompt."""
        index, visit = next(self.anchor_order)
        key = ("anchor", index)
        caption = self.embedding(self.anchor_index[index])
        hw = frame_grid({}, self.plan["size"])
        n = self.plan["trajectory"]
        point = visit % n
        sigma = 1.0 - point / n
        if not point:
            x = torch.randn(
                (math.prod(hw), 128), device="cuda", generator=self.anchor_noise
            )
        else:
            x = self.states.pop(key).cuda()
        state = x[None].expand(2, -1, -1)
        # Some kernels choose different forward paths when no gradient is needed.
        # Use the student's layout and dispatch, with the adapter disabled. Detach
        # immediately so the frozen reference never participates in backprop.
        count = 1 if self.serial else 2
        with torch.enable_grad():
            source = state[:count].detach().contiguous().requires_grad_()
            base = predict(self.model, source, [caption] * count, hw, sigma).detach()
        if point < n - 1:
            self.states[key] = (x - base[0] / n).cpu()
        goal = Objective("anchor", base.expand_as(state), self.plan["anchor_weight"])
        return index, Sample(state, caption, hw, sigma, 1.0, (goal,))


def backward_sample(model, bank, sample, serial):
    """Accumulate weighted gradients and retain the separate, unweighted MSEs."""
    values = {goal.name: [] for goal in sample.goals}
    batch = 1 if serial else len(SIDES)
    for start in range(0, len(SIDES), batch):
        region = slice(start, start + batch)
        bank.enable(
            SIDES[region], math.prod(sample.hw) + len(sample.caption), sample.strength
        )
        try:
            # Keep the streaming callbacks live even before the first adapter.
            state = sample.state[region].detach().contiguous().requires_grad_()
            pred = predict(
                model, state, [sample.caption] * batch, sample.hw, sample.sigma
            )
            total = None
            for goal in sample.goals:
                losses = checked(
                    (pred - goal.target[region]).square().mean((1, 2)), "滑块损失"
                )
                term = losses.sum() * (goal.coefficient / len(SIDES))
                total = term if total is None else total + term
                values[goal.name].extend(losses.detach().tolist())
            # Keep the signs in effect until checkpoint recomputation ends.
            total.backward()
        finally:
            bank.disable()
    return values


def backward(model, bank, x, targets, caption, hw, sigma, strength, serial):
    sample = Sample(x, caption, hw, sigma, strength, (Objective("text", targets, 1.0),))
    return backward_sample(model, bank, sample, serial)["text"]


def accumulate(model, bank, data, i, visit, serial):
    """One optimizer step may combine a pair, its text contrast and an anchor."""
    kind, samples = data.next(i, visit)
    totals = [0.0, 0.0]
    metrics = dict(
        objective=kind,
        sigma=samples[0].sigma,
        weight=samples[0].strength,
        loss_image=None,
        loss_text=None,
        loss_anchor=None,
    )

    def add(sample):
        values = backward_sample(model, bank, sample, serial)
        for goal in sample.goals:
            raw = values[goal.name]
            metrics["loss_" + goal.name] = sum(raw) / len(SIDES)
            for j, loss in enumerate(raw):
                totals[j] += goal.coefficient * loss

    for sample in samples:
        add(sample)
    if data.anchor_index:
        index, anchor = data.anchor()
        metrics.update(anchor_row=index, anchor_sigma=anchor.sigma)
        add(anchor)
    metrics.update(
        loss=sum(totals) / len(SIDES), negative=totals[0], positive=totals[1]
    )
    return metrics


def step_gradients(bank, params, optim, first):
    if first:
        for path, pair in bank.weights.items():
            if any(p.grad is None for p in pair):
                raise RuntimeError(f"投影未参与梯度计算 · {path}")
    norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    if first and norm == 0:
        raise ValueError("正负两端没有产生有效的方向梯度。请检查描述或配对图。")
    optim.step()
    return norm


def export(plan, bank):
    """Single standard model-only adapter. No branch prefixes or sidecar."""
    path = Path(plan["staging"]) / (plan["name"] + ".safetensors")
    weights = bank.tensors()
    if not any(
        t.count_nonzero() for k, t in weights.items() if k.endswith(".lora_up.weight")
    ):
        raise ValueError("滑块权重全为零。")
    metadata = dict(
        ss_network_module="networks.lora",
        ss_sd_model_name=Path(plan["model"]).name,
        ss_base_model_version="MOSS-Image",
        ss_steps=str(plan["steps"]),
        ss_network_dim=str(plan["rank"]),
        ss_network_alpha=str(plan["rank"]),
        km_format=FORMAT,
        km_negative=plan["labels"]["negative"],
        km_positive=plan["labels"]["positive"],
    )
    save_file(weights, path, metadata=metadata)
    data = load_file(path)
    if data.keys() != weights.keys() or any(
        not torch.equal(v, data[k]) for k, v in weights.items()
    ):
        raise ValueError(f"{path.name} 回读校验失败。")


def train(plan, cache, folder):
    model, engines, serial, slots = net(plan)
    bank = None
    try:
        bank = ConceptAxis(
            model, projections(plan["preset"]), plan["rank"], plan["seed"], "cuda"
        )
        params = bank.params()
        if sum(p.numel() for p in params) != plan["params"]:
            raise ValueError("底模投影与预计训练参数量不符。")
        opt = torch.optim.AdamW(
            params,
            lr=plan["lr"],
            weight_decay=0.0,
            foreach=False,
        )
        data = Examples(plan, cache, model, serial)
        count = len(plan["rows"])
        sequence = schedule(count, plan["steps"], plan["seed"])
        completed = restore_if_requested(plan, folder, bank, opt, data, sequence)
        print(f"正负共用 {plan['params']:,} 个参数 · {plan['steps']} 步", flush=True)
        mode = "a" if completed else "w"
        with (folder / "metrics.jsonl").open(
            mode, encoding="utf-8", buffering=1
        ) as log:
            for step, (i, visit) in enumerate(sequence, completed + 1):
                start = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                measured = accumulate(model, bank, data, i, visit, serial)
                norm = step_gradients(bank, params, opt, step == 1)
                engines.after_step()
                torch.cuda.synchronize()
                stats = dict(
                    step=step,
                    steps=plan["steps"],
                    row=i,
                    **measured,
                    group_weight=plan["rows"][i].get("weight", 1.0),
                    concept=plan["rows"][i].get("concept", 1),
                    grad_axis=norm,
                    step_time=time.perf_counter() - start,
                    vram_peak_alloc=torch.cuda.max_memory_allocated() / 2**30,
                    vram_peak_reserved=torch.cuda.max_memory_reserved() / 2**30,
                    slots=slots,
                    serial=serial,
                )
                content = json.dumps(stats, allow_nan=False)
                log.write(content + "\n")
                (folder / "slider-progress.json").write_text(content, encoding="utf-8")
                print(
                    f"{step}/{plan['steps']} · {stats['objective']} · 负端 {stats['negative']:.6f} · 正端 {stats['positive']:.6f}",
                    flush=True,
                )
                if pause_if_requested(plan, folder, step, bank, opt, data):
                    return
        export(plan, bank)
        print("标准 LoRA 已回读校验。", flush=True)
    finally:
        if bank is not None:
            bank.close()
        engines.close()


def main(config, phase, cache):
    import gc

    from kohakumoss_kernels.tuning.tuner import set_mode

    set_mode("table")
    plan = json.loads(config.read_text(encoding="utf-8"))
    if plan.get("format") != FORMAT:
        raise ValueError("滑块方案版本不匹配，请重新检查。")
    if [tuple(x) for x in plan["weights_info"]] != [
        stamp(plan[k]) for k in ("model", "encoder", "vae") if plan[k]
    ]:
        raise ValueError("底模或编码器文件已变化，请重新检查滑块方案。")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise ValueError("滑块训练需要支持原生 BF16 的 NVIDIA 显卡，请检查所选 GPU。")
    torch.set_num_threads(min(os.cpu_count() or 1, 6))
    torch.manual_seed(plan["seed"])
    if phase == "encode":
        encode_text(plan, cache)
        if plan["mode"] != "text":
            gc.collect()
            torch.cuda.empty_cache()
            encode_pairs(plan, cache)
    elif phase == "train":
        train(plan, cache, config.parent)
    else:
        raise ValueError("未知滑块阶段。")


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "显存不足。请降低滑块分辨率、Rank 或训练层范围，并关闭其他占用显存的程序。"
        ) from exc
