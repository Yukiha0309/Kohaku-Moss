"""Isolated GPU timing for one MOSS-Image Rank-32 optimizer update. No model or dataset."""

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "launcher"), str(ROOT / "src"), str(ROOT)]
NAMES = ("adamw", "adamw16", "adamw8bit", "adamw8bit_kernel", "muon")


def ensure_idle():
    from core import backend, folders, read

    if any(
        read(f / backend.STATUS_FILE).get("state")
        in {"starting", "running", "stopping"}
        for f in folders()
    ):
        raise SystemExit("请等训练结束后再测优化器。")


def parameters(torch):
    shapes = [((32, 3072), 210), ((3072, 32), 210), ((16384, 32), 42), ((32, 8192), 42)]
    torch.manual_seed(20261229)
    for shape, n in shapes:
        for i in range(n):
            yield (
                torch.randn(shape, device="cuda") * 0.02,
                torch.randn(shape, device="cuda") * 0.001,
            )


def run(name, repetitions=11):
    import torch

    from kohakumoss.adapters.train.groups import build
    from kohakumoss.training.optim.optimizers import factory

    ensure_idle()
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if name == "adamw16" else torch.float32
    entries = []
    for i, (initial, gradient) in enumerate(parameters(torch)):
        p = torch.nn.Parameter(initial.to(dtype=dtype))
        p.grad = gradient.to(dtype=dtype)
        factor = "lora_down" if p.size(0) == 32 else "lora_up"
        entries.append(
            (f"layer_{i}.{factor}.weight", factor + ".weight", p, ("lora_up",))
        )
    groups = build(entries, 1e-4, 0.01, "moss", name == "muon", 1.0)
    optim = getattr(factory, "build_" + name)(groups, device, 1e-4, (0.9, 0.999), 1e-8)
    sample = []
    for _ in range(3):
        optim.step()
    torch.cuda.synchronize()
    ensure_idle()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repetitions):
        before = time.perf_counter()
        optim.step()
        torch.cuda.synchronize()
        sample.append((time.perf_counter() - before) * 1000)
    peak = torch.cuda.max_memory_allocated()
    states = {
        value.untyped_storage().data_ptr(): value.untyped_storage().nbytes()
        for state in optim.state.values()
        for value in state.values()
        if torch.is_tensor(value) and value.is_cuda
    }
    finite = bool(
        torch.stack([torch.isfinite(p).all() for _, _, p, _ in entries]).all().item()
    )
    return dict(
        optimizer=name,
        parameters=sum(p.numel() for _, _, p, _ in entries),
        dtype=str(dtype),
        tensors=len(entries),
        finite=finite,
        stateMiB=round(sum(states.values()) / 2**20, 2),
        peakMiB=round(peak / 2**20, 2),
        medianMs=round(statistics.median(sample), 3),
        ms=[round(v, 3) for v in sample],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer", choices=NAMES)
    parser.add_argument("--repetitions", type=int, choices=range(5, 51), default=11)
    args = parser.parse_args()
    ensure_idle()
    import torch

    if not torch.cuda.is_available() or torch.cuda.mem_get_info(0)[0] < 3 * 2**30:
        raise SystemExit("需要一张有至少 3 GiB 空闲显存的 CUDA 显卡。")
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                warmup=3,
                repetitions=args.repetitions,
            )
        ),
        flush=True,
    )
    for name in [args.optimizer] if args.optimizer else NAMES:
        try:
            result = run(name, args.repetitions)
        except (Exception, SystemExit) as e:
            result = {"optimizer": name, "error": str(e)[:600]}
        print(json.dumps(result, ensure_ascii=False), flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
