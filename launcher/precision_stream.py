"""Frozen MOSS ring with variable-size slots and one-way BF16 restoration."""

import math
import time

import torch
from adaptive import MIB, PARTS, packed_ring


def slot_sizes(sizes, n):
    if not 2 <= n <= len(sizes):
        raise ValueError("invalid slot count")
    if n == len(sizes):
        return list(sizes)
    return sizes[: n - 2] + [max(sizes[n - 2 :])] * 2


def cutoff(steps, percent):
    """Number of *completed* optimizer updates at switch, including on resume."""
    if steps < 2 or not 1 <= percent <= 99:
        raise ValueError("渐进精度至少需要两个训练步和有效的收尾比例。")
    return max(1, steps - math.ceil(steps * percent / 100))


def _events(ring, n):
    from kohakumoss.offload.weights.streaming.events import SlotEvents

    if ring.device.type == "cuda":
        torch.cuda.synchronize(ring.device)
        return SlotEvents(ring.copier.dm, ring.device, n)
    return None


def repack(ring, n):
    """Stage only new storage. Commit after all events and allocations succeed.

    Full host/device synchronization is deliberate here: this operation is
    allowed only at completed-step boundaries. Reuse unchanged resident slots.
    """
    if ring.copier.trainable:
        raise ValueError("only frozen rings are supported")
    sizes = slot_sizes(ring.block_bytes, n)
    events = _events(ring, n)
    kept = len(sizes) if n == ring.n else n - 2
    shared = min(ring.keep, kept)
    buffers = ring.buffers[:shared]
    pool = ring.buffers[shared:]
    for size in sizes[shared:]:
        index = next((i for i, b in enumerate(pool) if b.nbytes == size), None)
        buffers.append(
            pool.pop(index)
            if index is not None
            else torch.empty(size, dtype=torch.uint8, device=ring.device)
        )
    slots = ring.slots[:shared] + [{} for _ in range(n - shared)]
    held = ring.held[:shared] + [None] * (n - shared)
    age = ring.age[:shared] + [0] * (n - shared)
    mapping = {b: i for i, b in enumerate(held) if b is not None}
    views = {k: v for k, v in ring.views.items() if k[0] < shared}
    ring.slots, ring.held, ring.age, ring.slot_of = slots, held, age, mapping
    ring.views, ring.buffers = views, buffers
    ring.keep, ring.n_slots, ring.active = kept, n, None
    if events is not None:
        ring.copier.ready, ring.copier.free = events.ready, events.free
    refresh_exclusions(ring)


def refresh_exclusions(ring):
    offload = getattr(ring, "_km_offload", None)
    if offload is not None:
        offload.skip.difference_update(ring._km_ptrs)
        ring._km_ptrs = {
            t.untyped_storage().data_ptr() for t in ring.storages() if t.numel()
        }
        offload.skip.update(ring._km_ptrs)


def track_offload():
    import importlib

    app = importlib.import_module("kohakumoss.memory.apply")
    build = app.build_runner

    def runner(checkpoint_value, layers, offload=None, weight_stream=None):
        if (
            offload is not None
            and weight_stream is not None
            and not weight_stream.trainable
        ):
            ring = weight_stream.ring
            ring._km_offload = offload
            ring._km_ptrs = set()
            refresh_exclusions(ring)
        return build(
            checkpoint_value, layers, offload=offload, weight_stream=weight_stream
        )

    app.build_runner = runner


class PrecisionStream:
    def __init__(self, options, plan, report):
        self.options = options
        self.plan = plan or {}
        self.report = report
        self.stream = None
        self.blocks = None
        self.dense = False
        self.controller = None
        self.original = options.get("original")
        self.tail = options.get("tail_pct")
        report.update(denseSteps=0, int8Steps=0)

    def install(self):
        from kohakumoss.offload.weights import stream

        native = stream.SlotRing
        mixed = packed_ring(native)
        old = stream.WeightStream.__init__
        owner = self

        def create(host, layout, device, slots, keep, copier, stats):
            if copier.trainable or "proj.q:q" not in layout and "proj.q" not in layout:
                return native(host, layout, device, slots, keep, copier, stats)
            return mixed(host, layout, device, slots, keep, copier, stats)

        def initialize(instance, blocks, *args, **kwargs):
            old(instance, blocks, *args, **kwargs)
            if isinstance(instance.ring, mixed) and owner.stream is None:
                owner.attach(instance, blocks)

        stream.SlotRing = create
        stream.WeightStream.__init__ = initialize

    def attach(self, instance, blocks):
        from kohakumoss.offload.weights.streamed_weights import StreamedQuantWeight

        ring = instance.ring
        projections, alt = set(), set()
        want = set(self.plan.get("grad16", []))
        for i, block in enumerate(blocks):
            for part in PARTS:
                lin = block.proj[part]
                name = f"layers.{i}.proj.{part}"
                if isinstance(lin.base, StreamedQuantWeight):
                    if lin.base.rotation or lin.base.weight_stream is not instance:
                        raise ValueError("联合调度要求原始 BF16 权重加载的 INT8 主层。")
                    if name in want:
                        if lin.base.int8_dgrad != "int8":
                            raise ValueError("梯度校准与实际计算模式不符。")
                        lin.base.int8_dgrad = "16bit"
                        alt.add(name)
                elif "proj." + part in instance.host[i]:
                    projections.add(name)
                else:
                    raise ValueError("无法匹配主层精度。")
        if self.plan and (
            projections != set(self.plan["selected"])
            or alt != want
            or ring.n_slots != self.plan["slots"]
            or ring.keep != self.plan["keep"]
        ):
            raise ValueError("校准与实际驻留和精度布局不符。")
        self.stream, self.blocks = instance, list(blocks)
        if self.options.get("all_dense"):
            self.dense = True
            self.report.update(denseCount=len(projections), bf16From=1, allDense=True)
        # The plan charges one extra byte per protected BF16 element. Use
        # the identical units during a resize; INT8 scale vectors and
        # per-storage alignment belong to the overall device budget.
        ring.protected_bytes = [
            sum(block["proj." + p].numel() for p in PARTS if "proj." + p in block)
            for block in instance.host
        ]
        if (
            self.plan
            and sum(slot_sizes(ring.protected_bytes, ring.n_slots))
            > self.plan["budget"] * MIB
        ):
            raise ValueError("实际 BF16 主层投影超出校准预算。")
        self.report.update(
            depth=instance.n,
            initialBF16=len(projections),
            grad16=len(alt),
            initialMiB=round(sum(b.nbytes for b in ring.buffers) / MIB, 2),
        )
        if self.controller:
            self.controller.attach_ring(ring)
        print("[Kohaku precision]", self.report, flush=True)

    def before(self, driver, step):
        if self.stream is None:
            raise RuntimeError("未找到受支持的冻结主层环形加载器，已停止精度切换。")
        # The reloaded model starts in its configured base precision. Rebuild
        # counters from completed updates, but still promote the new weights.
        if step and not (self.report["denseSteps"] or self.report["int8Steps"]):
            split = cutoff(driver.steps, self.tail) if self.tail else driver.steps
            prior = 0 if self.options.get("all_dense") else min(step, split)
            self.report.update(int8Steps=prior, denseSteps=step - prior)
        if not self.tail:
            return
        if self.options.get("all_dense"):
            self.report["totalSteps"] = driver.steps
            return
        at = cutoff(driver.steps, self.tail)
        self.report.update(totalSteps=driver.steps, bf16From=at + 1)
        if step >= at and not self.dense:
            start = time.perf_counter()
            self.promote()
            self.dense = True
            self.report.update(
                switchedAt=at + 1, switchSeconds=round(time.perf_counter() - start, 3)
            )
            print("[Kohaku BF16]", self.report, flush=True)

    def after(self):
        self.report["denseSteps" if self.dense else "int8Steps"] += 1

    @torch.no_grad()
    def promote(self):
        from calibrate import weight
        from mixed_precision import verify_model
        from safetensors import safe_open

        from kohakumoss.offload.host.arena import HostArena
        from kohakumoss.offload.weights.streamed_weights import StreamedWeight

        path = verify_model(self.original)
        stream = self.stream
        ring = stream.ring
        if self.original["depth"] != stream.n:
            raise ValueError("精修模型层数与训练模型不符。")
        specs = [
            (b.proj[p].base.shape, torch.bfloat16) for b in self.blocks for p in PARTS
        ]
        torch.cuda.synchronize(stream.device)
        payload = sum(math.prod(s) * 2 for s, _ in specs)
        # Prefer a single pinned arena. On a RAM-constrained host use
        # safetensors-backed views and the upstream two-stage copier.
        use_arena = stream.pinned and _has_headroom(payload)
        arena = HostArena(specs, True, stream.device) if use_arena else None
        host = [{} for _ in self.blocks]
        layout = {}
        handles = []
        with safe_open(str(path), framework="pt", device="cpu") as model:
            for i, block in enumerate(self.blocks):
                for p in PARTS:
                    lin = block.proj[p]
                    key = "proj." + p
                    w = weight(model, i, p, "cpu")
                    if w.shape != lin.base.shape or not w.is_contiguous():
                        raise ValueError(f"精修权重形状不符，层 {i}，{p}。")
                    layout[key] = w.shape, w.dtype
                    host[i][key] = arena.fill(len(handles), w) if arena else w
                    handles.append((lin, StreamedWeight(stream, i, key, w.shape)))
        if arena:
            arena.finish()
        verify_model(self.original)
        old = sum(t.nbytes for t in ring.buffers)
        sizes = [sum((t.nbytes + 255) // 256 * 256 for t in b.values()) for b in host]
        target = max(2, min(ring.n_slots, old // max(sizes)))
        # The new host weights are complete. No graph is alive here. Drop
        # old device views before allocating the wider device slots.
        ring.slots.clear()
        ring.views.clear()
        ring.buffers.clear()
        ring.keep = 0
        ring.block_bytes = sizes
        ring.protected_bytes = [0] * ring.n
        torch.cuda.empty_cache()
        while True:
            try:
                repack(ring, target)
                break
            except torch.cuda.OutOfMemoryError:
                if target <= 2:
                    raise
                target = max(2, target // 2)
                torch.cuda.empty_cache()
        ring.host = stream.host = host
        stream.layout = layout
        if stream.host_arena is not None:
            stream.host_arena.release()
        stream.host_arena = arena
        copier = stream.copier
        copier.staging, copier.staged = [{}, {}], [None, None]
        copier._copy = (
            type(copier).copy_pinned
            if arena and arena.pinned
            else type(copier).copy_staged
        )
        for lin, handle in handles:
            lin.set_base(handle)
        self.report.update(
            denseCount=len(handles),
            bf16Slots=target,
            bf16MiB=sum(ring.block_bytes) / MIB,
            host="pinned" if arena else "mapped",
        )
        if self.controller:
            self.controller.rebased(ring)


def _has_headroom(payload):
    try:
        import psutil

        return psutil.virtual_memory().available > payload + 3 * 1024**3
    except (ImportError, OSError):
        return False
