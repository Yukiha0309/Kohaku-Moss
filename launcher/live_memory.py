"""Adjust frozen CUDA ring residency at completed-step boundaries only.

Keep the existing WeightStream and SlotRing objects. WeightStream binds slot
methods during construction, and its copier owns per-slot stream events.
A resize therefore commits storage, residency indices and both event lists
together, after all prior work has finished.
"""

import math

import torch

MIB = 1 << 20


def recommend(
    current,
    depth,
    per,
    free,
    cached,
    next_work,
    full_work,
    reserve,
    cache_cap,
    grow,
    shrink=True,
):
    # Free blocks can be fragmented or unusable at the next tensor size.
    # Count only part of idle allocator memory, never count the live weights.
    available = free + int(cached * 0.70) - reserve
    headroom = available - next_work
    target = current
    if current and per:
        if headroom < 0 and shrink:
            target = max(2, current - math.ceil(-headroom / per))
        elif grow:
            room = max(0, available - full_work)
            # Prefer attention reuse to filling the last few slots: H2D
            # copies can overlap the forward; replay saves real GPU work.
            keep = min(cache_cap, int(room * 0.6))
            extra = max(0, (room - keep) // per)
            if extra >= 2 or extra >= depth - current:
                target = min(depth, current + min(extra, 4))
    budget = min(cache_cap, max(0, headroom - max(0, target - current) * per))
    return target, budget


def resize(ring, target, make_events=None):
    old = ring.n_slots
    if target == old:
        return
    if hasattr(ring, "block_bytes"):
        from precision_stream import repack

        return repack(ring, target)
    if not 2 <= target <= ring.n or ring.copier.trainable or hasattr(ring, "buffers"):
        raise ValueError("Unsupported streaming ring")
    copier = ring.copier
    if make_events is None:
        from kohakumoss.offload.weights.streaming.events import SlotEvents

        torch.cuda.synchronize(copier.device)

        def make_events(count):
            events = SlotEvents(copier.dm, copier.device, count)
            return events.ready, events.free

    # Do not touch the live ring if staging an extension fails.
    delta = max(0, target - old)
    extra = [
        {k: torch.empty_like(t) for k, t in ring.slots[0].items()} for _ in range(delta)
    ]
    ready, free = make_events(delta)
    slots = ring.slots[:target] + extra
    held = ring.held[:target] + [None] * delta
    ages = ring.age[:target] + [0] * delta
    mapping = {block: s for s, block in enumerate(held) if block is not None}
    rdy = copier.ready[:target] + ready
    rel = copier.free[:target] + free
    if not (len(slots) == len(held) == len(ages) == len(rdy) == len(rel) == target):
        raise ValueError("Inconsistent ring state")
    ring.slots, ring.held, ring.age, ring.slot_of = slots, held, ages, mapping
    copier.ready, copier.free = rdy, rel
    ring.keep = ring.n if target == ring.n else target - 2
    ring.active = None
    ring.n_slots = target
    if hasattr(ring, "_km_offload"):
        from precision_stream import refresh_exclusions

        refresh_exclusions(ring)


class Controller:
    def __init__(self, options, report):
        self.options = options
        self.report = report
        self.ring = None
        self.last = -10
        self.per = 0
        self.initial = 0
        self.frozen = False
        self.workspace = 0.48
        self.base = 0
        self.last_peak = 0
        self.tokens = 0
        self.cache_cap = options.get("reuse_mib", 0)
        self.retain_cap = options.get("retain_mib", 0)
        self.retain = 0
        self.mixed_budget = None
        self.fresh = False
        self.resuming = None
        self.observed_tokens = 0
        self.observations = 0
        self.transfer = None
        self.cache_quota, self.retain_quota = self.cache_cap, self.retain_cap
        if options.get("joint"):
            from transfer_budget import TransferBudget

            self.transfer = TransferBudget(report)
            self.report["joint"] = True
        self.reserve = options["reserve_mib"]
        report.update(
            reserveMiB=self.reserve,
            initial=0,
            current=0,
            changes=0,
            events=[],
            maxSlots=0,
            minSlots=0,
            maxTokens=0,
            cacheMiB=0,
        )

    def state_dict(self):
        # Only scalar policy decisions are portable. CUDA events, cache views,
        # resident layer tensors and the last free-memory reading are not.
        return dict(
            workspace=self.workspace,
            per=self.per,
            slots=self.ring.n_slots if self.ring is not None else 0,
            frozen=self.frozen,
        )

    def load_state_dict(self, state):
        if (
            not isinstance(state, dict)
            or type(state.get("workspace")) not in (float, int)
            or not math.isfinite(state["workspace"])
            or state["workspace"] <= 0
            or type(state.get("per")) is not int
            or state["per"] < 0
            or type(state.get("slots")) is not int
            or state["slots"] < 0
            or type(state.get("frozen")) is not bool
        ):
            raise ValueError("显存调度检查点无效。")
        self.resuming = state

    def _resume(self, step):
        # Run after any INT8 -> BF16 promotion has rebuilt the ring. Reapply
        # a reduction only on matching layouts. Gate new growth on fresh
        # measurements; another process may now occupy the previous VRAM.
        saved, self.resuming = self.resuming, None
        self.workspace = max(self.workspace, saved["workspace"])
        self.last = step
        self.report.update(resumedAt=step, priorSlots=saved["slots"])
        if self.per == saved["per"] and self.ring is not None:
            self.frozen = saved["frozen"]
            if self.options.get("dynamic") and 2 <= saved["slots"] < self.ring.n_slots:
                self.adjust(saved["slots"], step, "恢复已缩减的驻留槽位")

    def attach_ring(self, ring):
        self.per = max(
            1, math.ceil(sum(x.nbytes for x in ring.slots[0].values()) / MIB)
        )
        if hasattr(ring, "block_bytes"):
            self.per = math.ceil(max(ring.block_bytes) / MIB)
        self.initial = ring.n_slots
        self.ring = ring
        self.report.update(
            initial=ring.n_slots,
            current=ring.n_slots,
            minSlots=ring.n_slots,
            maxSlots=ring.n_slots,
            depth=ring.n,
            perMiB=self.per,
        )

    def rebased(self, ring):
        previous = dict(self.report)
        self.attach_ring(ring)
        self.mixed_budget = None
        self.report.update(
            initial=previous["initial"],
            maxSlots=max(previous["maxSlots"], ring.n_slots),
            minSlots=min(previous["minSlots"], ring.n_slots),
        )
        self.fresh = True
        self.observed_tokens = self.observations = 0
        if self.transfer:
            self.transfer.reset()
        self.frozen = False

    def adjust(self, target, index, reason):
        ring = self.ring
        if ring is None or target == ring.n_slots:
            return
        old = ring.n_slots
        if self.frozen and target > old:
            return
        try:
            resize(ring, target)
        except torch.cuda.OutOfMemoryError:
            if target < old:
                raise
            self.frozen = True
            self.report["reason"] = "扩容时显存不足，已保留原槽位并停止扩容"
        if ring.n_slots != target:
            torch.cuda.empty_cache()
            return
        if target < old:
            torch.cuda.empty_cache()
        self.last = index
        r = self.report
        r["changes"] += 1
        r["current"] = target
        r["maxSlots"] = max(r["maxSlots"], target)
        r["minSlots"] = min(r["minSlots"], target)
        event = dict(step=index, old=old, new=target, reason=reason)
        r["events"] = (r["events"] + [event])[-16:]
        print("[Kohaku memory]", event, flush=True)

    def before(self, device, group, step):
        from kohakumoss.training.step import image_token_count

        if self.resuming is not None:
            self._resume(step)
        self.tokens = max(image_token_count(t) + int(t.text_len.sum()) for t in group)
        self.report["maxTokens"] = max(self.report["maxTokens"], self.tokens)
        if self.transfer:
            self.transfer.read()
            self.cache_quota, self.retain_quota = self.transfer.quota(
                self.cache_cap, self.retain_cap
            )
        self.base = torch.cuda.memory_allocated(device) / MIB
        self.last_peak = torch.cuda.max_memory_allocated(device) / MIB
        if self.options.get("dynamic") and self.ring is None:
            self.report["reason"] = "未检测到兼容的冻结权重环形加载器，保持原生驻留策略"
        # Establish an unmodified first-step baseline, including lazy
        # optimiser state allocation. Growth is based on the next batch.
        self.retain = 0
        if not step or self.fresh:
            self.fresh = False
            self.report.update(cacheMiB=0, retainMiB=0)
            return 0
        mem = torch.cuda.memory_stats(device)
        free = int(torch.cuda.mem_get_info(device)[0] // MIB)
        cached = max(
            0,
            (
                mem["reserved_bytes.all.current"]
                - mem["allocated_bytes.all.current"]
                - mem.get("inactive_split_bytes.all.current", 0)
            )
            // MIB,
        )
        ring = self.ring if self.options.get("dynamic") else None
        bound = max(self.tokens, self.options["max_tokens"])
        full = math.ceil(self.workspace * bound)
        work = math.ceil(self.workspace * self.tokens)
        target, budget = recommend(
            ring.n_slots if ring else 0,
            ring.n if ring else 0,
            self.per,
            free,
            cached,
            work,
            full,
            self.reserve,
            self.cache_cap + self.retain_cap,
            step - self.last >= 4 and not self.frozen,
        )
        if self.options.get("joint") or self.retain_cap or hasattr(ring, "block_bytes"):
            target, budget = self.allocate(ring, free, cached, work, full, step)
        if ring is not None:
            self.adjust(
                target,
                step + 1,
                "训练余量" if target > ring.n_slots else "释放空间",
            )
        if self.frozen:
            budget = 0
        budget = max(0, budget)
        cache = min(self.cache_quota, budget)
        self.retain = min(self.retain_quota, budget - cache)
        self.report.update(
            freeMiB=free, cacheMiB=cache, workMiB=work, retainMiB=self.retain
        )
        self.base = torch.cuda.memory_allocated(device) / MIB
        return cache * MIB

    def allocate(self, ring, free, cached, work, full, step):
        cap = self.cache_quota + self.retain_quota
        room = int(free + cached * 0.60 - self.reserve)
        if ring is None:
            return 0, max(0, min(cap, room - work))
        n = ring.n_slots
        if hasattr(ring, "block_bytes"):
            from precision_stream import slot_sizes

            def cost(k):
                return sum(slot_sizes(ring.block_bytes, k)) / MIB
        else:

            def cost(k):
                return k * self.per

        total = room + cost(n)
        target = n
        # Reserve attention first. Evict cold slots under pressure, grow
        # gradually only if even a full-sized batch still fits.
        want = min(self.cache_quota, int(max(0, total - cost(2) - full)))
        goal = total - max(work, min(full, work + 256)) - want
        pressure = max(0, self.reserve - free)
        if pressure > 128:
            goal = min(goal, cost(n) - pressure)
        if cost(n) > goal and (
            cost(n) + work > total or step - self.last >= 4 or pressure > 128
        ):
            viable = [k for k in range(2, n + 1) if cost(k) <= goal]
            target = max(viable, default=min(range(2, n + 1), key=cost))
        elif (
            step - self.last >= 4
            and not self.frozen
            and self.observations >= 3
            and (
                self.observed_tokens >= 0.85 * self.options["max_tokens"]
                or self.observations >= 8
            )
            and free >= self.reserve + 2 * self.per
        ):
            for k in range(n + 1, min(n + 4, ring.n) + 1):
                if self.mixed_budget is not None and (
                    sum(slot_sizes(ring.protected_bytes, k)) > self.mixed_budget * MIB
                ):
                    # A future shrink must be safe at every intervening size.
                    break
                if cost(k) + cap + full > total:
                    continue
                target = k
        # Only count reclaimed bytes on the following step. They might be
        # fragmented, or the driver may reclaim them for the display.
        budget = max(0, min(cap, math.floor(total - max(cost(n), cost(target)) - work)))
        self.report.update(weightMiB=round(cost(target), 1), headroomMiB=room)
        return target, budget

    def after(self, device, reused):
        self.observations += 1
        self.observed_tokens = max(self.observed_tokens, self.tokens)
        peak = torch.cuda.max_memory_allocated(device) / MIB
        # Passively read the trainer's peak window, never reset its metrics.
        if peak > self.last_peak and self.tokens > 0:
            used = peak - self.base - reused / MIB
            self.workspace = max(self.workspace, used / self.tokens)
        self.report["perTokenMiB"] = round(self.workspace, 5)

    def install(self, capture_ring=True):
        from kohakumoss.offload.weights import stream
        from kohakumoss.training.callbacks.evaluate import SampleGrid

        saved = stream.SlotRing

        def capture(host, layout, device, n_slots, keep, copier, stats):
            ring = saved(host, layout, device, n_slots, keep, copier, stats)
            if (
                self.ring is None
                and not copier.trainable
                and hasattr(copier, "ready")
                and not hasattr(ring, "buffers")
                and any(k.startswith("proj.") for k in layout)
                and torch.device(device).type == "cuda"
            ):
                self.attach_ring(ring)
            return ring

        if capture_ring:
            stream.SlotRing = capture
        sample = SampleGrid.on_step_end

        def protected(grid, state, out):
            if self.ring is not None and self.ring.n_slots > self.initial:
                self.adjust(self.initial, state.step, "采样预留")
            return sample(grid, state, out)

        SampleGrid.on_step_end = protected
