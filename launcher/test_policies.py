"""Model-free checks for runtime scheduling, configuration and checkpoint state."""

import copy
import math
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import core
import engine_plus
import feedback_lr
import live_memory
import token_packing
import torch

from kohakumoss_data.resolution.batching import BatchLimits, greedy_tokens


class Options(unittest.TestCase):
    def test_temporary_residency_does_not_change_profile(self):
        import bridge
        import cache_ops
        import layer_plan

        with tempfile.TemporaryDirectory() as td:
            v = core.defaults(
                dict(
                    dataset=td,
                    weights=td,
                    output=td,
                    cache="offline",
                    stream_resident="35",
                    stream_override="none",
                    slot_plan="dynamic",
                )
            )
            _, dest = core.config(v)
            ready = {k: dict(missing=0, bad=0) for k in ("latents", "text")}
            with (
                patch.object(layer_plan, "slots", return_value=dict(n=18)),
                patch.object(cache_ops, "inspect", return_value=ready),
                patch.object(bridge, "progress"),
                patch.object(bridge, "check_stop"),
                patch.object(bridge, "run_stage"),
                patch.object(bridge, "save_profile") as save,
            ):
                bridge.worker(dict(action="train", form=v), Path(td))
            saved = save.call_args.args[0]
            self.assertEqual(saved["stream_resident"], "35")
            self.assertEqual(saved["stream_override"], "none")
            cfg = core.read(dest / "config.json")
            self.assertEqual(
                cfg["MEMORY_OVERRIDES"], dict(stream="ring", stream_resident=18)
            )
            self.assertTrue(core.read(dest / "layer_plan.json")["runtime"]["dynamic"])

    def test_configs(self):
        import bridge
        import layer_plan

        with tempfile.TemporaryDirectory() as td:
            v = core.defaults(
                dict(
                    dataset=td,
                    weights=td,
                    output=td,
                    cache="offline",
                    stream_override="ring",
                    base_precision="int8",
                    int8_compute="on",
                    optimizer="adamw",
                    precision="bf16",
                )
            )
            cfg, _ = core.config(v)
            self.assertFalse(engine_plus.enabled(v))
            self.assertFalse(layer_plan.emit(v, cfg, Path(td)))
            self.assertFalse((Path(td) / "layer_plan.json").exists())
            v.update(engine_plus.MODES, slot_plan="dynamic")
            cfg, _ = core.config(v)
            self.assertEqual(cfg["TOKEN_BUDGET"], "exact")
            self.assertTrue(cfg["INT8_COMPUTE"])
            plan = layer_plan.emit(v, cfg, Path(td))
            self.assertEqual(plan["runtime"]["lr"]["warmup"], cfg["SCHEDULE"]["warmup"])
            self.assertEqual(plan["runtime"]["fwd_tokens"], cfg["MAX_TOKENS"])
            self.assertTrue(plan["runtime"]["dynamic"])
            no_override = dict(v, stream_override="none")
            check, _ = core.config(no_override)
            self.assertEqual(check["MEMORY_OVERRIDES"]["stream"], "ring")
            self.assertEqual(no_override["stream_override"], "none")
            for bad in (
                dict(optimizer="muon"),
                dict(step_sync="deferred"),
                dict(cache="online"),
                dict(batching="count"),
                dict(precision="fp16"),
                dict(lr_floor="0"),
                dict(lr_window="3"),
                dict(opt_fuse="force"),
                dict(token_plan="yes"),
                dict(reserve_mib="32"),
                dict(reuse_mib="-2"),
                dict(pack_window="inf"),
                dict(algorithm="full"),
                dict(protect="adaptive"),
                dict(kernel="eager"),
                dict(int8_compute="off"),
            ):
                with self.subTest(**bad), self.assertRaises(ValueError):
                    core.config(dict(v, **bad))
            with patch.object(layer_plan, "slots", return_value={"n": 40}):
                b, e = layer_plan.auto(dict(v, stream_resident="12"))
                self.assertEqual((b["stream_resident"], e["n"]), ("12", 12))
            for label, t in core.trials(v, True):
                with self.subTest(label=label):
                    core.config(t)
            short = bridge.short_config(
                v, dict(cfg, CACHE_DIR=td), Path(td), "example", 8
            )
            self.assertEqual(short["TOKEN_BUDGET"], "exact")
            self.assertEqual(short["SAVE_FORMAT"], "none")


class Packing(unittest.TestCase):
    def test_mixed_lengths(self):
        r = {}
        pack = token_packing.Packing(16, r)
        sizes = [6, 6, 4, 4, 8, 5, 2, 5]
        items = list(range(len(sizes)))
        a = pack(items, sizes, BatchLimits(max_tokens=10))
        self.assertEqual(len(a), 4)
        self.assertGreater(r["before"], r["after"])
        self.assertEqual(sorted(sum(a, [])), items)
        self.assertEqual(r["largest"], 10)
        with self.assertRaises(ValueError):
            pack([1], [12], BatchLimits(max_tokens=10))

    def test_limits_and_determinism(self):
        rnd = random.Random(157)
        for _ in range(230):
            tokens = rnd.randint(5, 6000)
            sizes = [rnd.randint(1, tokens) for i in range(rnd.randrange(145))]
            cap = rnd.randrange(6)
            limits = BatchLimits(max_tokens=tokens, max_samples=cap)
            items = list(range(len(sizes)))
            orig = greedy_tokens(items, sizes, limits)
            p = token_packing.Packing(rnd.choice([8, 16, 64, 128]), {})
            got = p(items, sizes, limits)
            self.assertEqual(sorted(sum(got, [])), items)
            self.assertEqual(got, p(items, sizes, limits))
            self.assertLessEqual(len(got), len(orig))
            for b in got:
                self.assertTrue(b)
                self.assertLessEqual(sum(sizes[i] for i in b), tokens)
                if cap:
                    self.assertLessEqual(len(b), cap)


class LearningRate(unittest.TestCase):
    def test_pause_and_recovery(self):
        logic = feedback_lr.Feedback(4, 0.5, 3)
        for loss in [3, 4, 1]:
            self.assertIsNone(logic.observe(loss, 0.4, True))
        for _ in range(3):
            for value in [1.0, 1.0, 100.0, 1.0]:
                logic.observe(value, 0.01, True)
        self.assertAlmostEqual(logic.factor, 0.85)
        for _ in range(4):
            logic.observe(4.0, 0.1, True)
        self.assertAlmostEqual(logic.factor, 0.85 * 0.75)
        logic.observe(math.nan, 0.0, False)
        self.assertEqual(logic.factor, 0.5)
        for i in range(24):
            for _ in range(4):
                logic.observe(2.0**-i, 0.1, True)
            self.assertTrue(0.5 <= logic.factor <= 1)
        self.assertEqual(logic.factor, 1.0)

    def test_schedule_groups_and_restore(self):
        from kohakumoss.training.optim.schedule import build_schedule

        class Sim:
            def __init__(self):
                self.optimizer = torch.optim.AdamW(
                    [
                        dict(params=[torch.nn.Parameter(torch.ones(1))], lr=1.0e-4),
                        dict(params=[torch.nn.Parameter(torch.ones(1))], lr=2.0e-4),
                    ]
                )
                self.schedule = build_schedule(
                    self.optimizer, dict(mode="cosine", warmup=2), 36
                )
                self.last_loss = 1.0
                self.last_norm = 0.2

            @property
            def lr(self):
                return self.optimizer.param_groups[0]["lr"]

            def state_dict(self):
                return dict(
                    opt=self.optimizer.state_dict(), sched=self.schedule.state_dict()
                )

            def load_state_dict(self, s):
                self.optimizer.load_state_dict(s["opt"])
                self.schedule.load_state_dict(s["sched"])

            def step(self):
                self.optimizer.step()
                self.schedule.step()
                return True

        def make():
            b = Sim()
            feedback_lr.connect(b, feedback_lr.Feedback(4, 0.5, 2), {})
            return b

        a = make()
        for _ in range(15):
            a.step()
        self.assertAlmostEqual(a.lr / a.schedule.get_last_lr()[0], 0.85)
        b = make()
        b.load_state_dict(copy.deepcopy(a.state_dict()))
        for _ in range(18):
            self.assertEqual(a.lr, b.lr)
            self.assertEqual(2 * b.lr, b.optimizer.param_groups[1]["lr"])
            self.assertLessEqual(a.lr, a.schedule.get_last_lr()[0])
            a.step()
            b.step()


class Memory(unittest.TestCase):
    def test_failed_expansion_keeps_shrinking_available(self):
        ctrl = live_memory.Controller(dict(reserve_mib=1024, dynamic=True), {})
        ring = SimpleNamespace(n_slots=3, n=6, slots=[{"a": torch.empty(1)}])
        ctrl.attach_ring(ring)
        with (
            patch.object(
                live_memory, "resize", side_effect=torch.cuda.OutOfMemoryError()
            ) as attempt,
            patch.object(torch.cuda, "empty_cache"),
        ):
            ctrl.adjust(5, 2, "训练余量")
            ctrl.adjust(5, 3, "训练余量")
        attempt.assert_called_once()
        self.assertTrue(ctrl.frozen)
        self.assertEqual(ctrl.report["current"], 3)
        self.assertEqual(ctrl.report["changes"], 0)
        with (
            patch.object(
                live_memory, "resize", side_effect=lambda r, n: setattr(r, "n_slots", n)
            ),
            patch.object(torch.cuda, "empty_cache"),
        ):
            ctrl.adjust(2, 4, "释放空间")
        self.assertEqual(ctrl.report["current"], 2)
        self.assertEqual(ctrl.report["changes"], 1)

    def test_budget(self):
        plan = live_memory.recommend
        self.assertEqual(
            plan(35, 42, 100, 2000, 0, 1600, 2600, 1000, 1024, True), (29, 0)
        )
        self.assertEqual(
            plan(35, 42, 100, 6000, 0, 1600, 2600, 1000, 1024, True), (39, 1024)
        )
        self.assertEqual(plan(40, 42, 100, 6000, 0, 1600, 2600, 1000, 0, True), (42, 0))
        self.assertEqual(plan(0, 0, 0, 200, 100, 400, 600, 512, 1024, False), (0, 0))
        self.assertEqual(
            plan(35, 42, 100, 8000, 0, 1600, 2600, 1000, 1024, False), (35, 1024)
        )

    def test_resize_sync_and_rollback(self):
        from kohakumoss.offload.weights.streaming.ring import SlotRing

        def events(n):
            return [0] * n, [0] * n

        copier = SimpleNamespace(
            trainable=False,
            ready=[0] * 3,
            free=[0] * 3,
            copy=lambda src, dst, slot, index: dst["a"].copy_(src["a"]),
            wait=lambda s: None,
            mark_free=lambda s: None,
        )
        host = [dict(a=torch.full((4, 3), i)) for i in range(8)]
        ring = SlotRing(
            host, dict(a=((4, 3), torch.int64)), "cpu", 3, 1, copier, dict(loads=0)
        )
        for sz in [3, 7, 2, 8, 6, 4, 5, 2]:
            live_memory.resize(ring, sz, events)
            order = [*range(8), *reversed(range(8)), 0]
            for i, j in zip(order, order[1:]):
                ring.ensure(i)
                ring.prefetch(j)
                self.assertTrue(torch.equal(ring.slot(i, "a"), host[i]["a"]))
                self.assertEqual(len(ring.slot_of), len(set(ring.slot_of.values())))
                self.assertEqual(len(copier.ready), sz)
                self.assertEqual(len(copier.free), sz)
                ring.release(i)
        old = dict(ring.slot_of)
        with (
            patch.object(
                torch, "empty_like", side_effect=torch.cuda.OutOfMemoryError()
            ),
            self.assertRaises(torch.cuda.OutOfMemoryError),
        ):
            live_memory.resize(ring, 8, events)
        self.assertEqual(ring.slot_of, old)
        self.assertEqual(ring.n_slots, 2)


if __name__ == "__main__":
    unittest.main()
