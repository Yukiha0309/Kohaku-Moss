"""CPU-only native checkpoint and pause protocol tests; no training or model files."""

import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import feedback_lr
import formal_pause
import layer_plan
import live_memory
import numpy as np
import torch

from kohakumoss.training import entry
from kohakumoss.training.callbacks.runner import CallbackRunner, SaveCheckpoint
from kohakumoss.training.checkpoint import CheckpointManager
from kohakumoss.training.drivers.common import Parts
from kohakumoss.training.optim.bundle.base import Bundle
from kohakumoss.training.optim.schedule import build_schedule
from kohakumoss.training.state import TrainState
from kohakumoss_data.loader.stateless import Loader


class Example(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Parameter(torch.tensor([0.25, 1.0]))

    def state_metadata(self):
        return {"origin": "pause-test"}


def fixture(folder, every=0, keep=1):
    # Real native Parts, Bundle, callbacks and manager with two CPU scalars.
    # Assign optimizer moments without running a training step.
    live = Example()
    ema = Example()
    ema.proj.data.add_(1)
    optim = torch.optim.AdamW(live.parameters(), lr=1e-3)
    optim.state[live.proj] = dict(
        step=torch.tensor(3.0),
        exp_avg=torch.tensor([1.0, 0.5]),
        exp_avg_sq=torch.tensor([1.5, 0.25]),
    )
    schedule = build_schedule(optim, dict(mode="cosine", warmup=0), 10)
    scaler = torch.nn.Module()
    scaler.register_buffer("scale", torch.tensor(1.0))
    bundle = Bundle(optim, schedule, scaler, optim.param_groups, 1.0)
    feedback = feedback_lr.Feedback(4, 0.5, 0)
    feedback_lr.connect(bundle, feedback, {})
    step_rng = torch.Generator().manual_seed(101)
    step = SimpleNamespace(
        rng_state=lambda: {"train": step_rng.get_state()},
        load_rng_state=lambda value: step_rng.set_state(value["train"]),
    )
    dataset = SimpleNamespace(
        cfg=SimpleNamespace(seed=1223),
        materialize=lambda index, rank, world: index,
    )
    loader = Loader(dataset, pin_memory=False)
    parts = Parts(live, ema, bundle, step, loader)
    manager = CheckpointManager(folder, keep_last=keep, final=every > 0)
    manager.after_save = Mock()
    runner = CallbackRunner(
        [SaveCheckpoint(every, manager, parts)] if every else [], last=10
    )
    return SimpleNamespace(
        runner=runner,
        checkpoints=manager,
        parts=parts,
        steps=10,
        rng=step_rng,
        feedback=feedback,
    )


class FormalPauseTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.output = self.root / "训练 01"
        self.request = self.root / "pause.request"
        self.result = self.root / "pause.json"
        self.env = dict(
            KM_PAUSE_FILE=str(self.request),
            KM_PAUSE_RESULT=str(self.result),
            KM_RESUME_FILE="",
        )
        self.config = dict(
            OUTPUT_DIR=str(self.root),
            RUN_NAME=self.output.name,
            STEPS=10,
            RESUME="",
            SAVE_EVERY=0,
        )
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())

    def test_command_only_wraps_train_even_without_optimization(self):
        for info in ({}, {"runtime": {}}):
            args = [
                ("validate", ["python", "-m", "check"]),
                ("cache", ["python", "-c", "pass"]),
                ("train", ["python", "-c", "pass"]),
            ]
            layer_plan.wrap(args, self.output, info)
            self.assertEqual(args[0][1], ["python", "-m", "check"])
            self.assertEqual(args[1][1][-1], "pass")
            code = args[-1][1][-1]
            self.assertIn("formal_pause.install(", code)
            self.assertEqual("from layer_plan import install" in code, bool(info))
            compile(code, "command", "exec")
        self.assertEqual(layer_plan.wrap(args[:1], self.output, {}), args[:1])
        with patch.dict(os.environ, {"KM_PAUSE_FILE": ""}):
            old = entry.run
            formal_pause.install()
            self.assertIs(old, entry.run)

    def test_pause_resume_restores_native_parts_and_dispatches_no_final_export(self):
        driver = fixture(self.output)
        state = TrainState(step=3, tokens=720, samples=8, text_tokens=10, joint_sq=12)
        driver.parts.loader.served = 6
        driver.parts.bundle.scaler.scale.fill_(128.0)
        driver.feedback.observe(2.5, 0.4, True)
        driver.feedback.observe(2.1, 0.6, True)
        driver.feedback.observe(2.0, 0.55, True)
        driver.feedback.factor = 0.75
        torch.rand(4, generator=driver.rng)
        expected_rng = driver.rng.get_state().clone()
        expected_global = torch.get_rng_state().clone()
        expected_python = random.getstate()
        expected_numpy = np.random.get_state()
        self.request.touch()
        cleanup, final = Mock(), Mock()

        def fake_run(config):
            tracked = entry.build_driver()
            try:
                tracked.runner.run(state, None)
                final()
            finally:
                cleanup()

        with (
            patch.dict(os.environ, self.env),
            patch.object(entry, "run", fake_run),
            patch.object(entry, "build_driver", return_value=driver),
        ):
            formal_pause.install()
            self.assertIs(entry.run(self.config), state)
        final.assert_not_called()
        cleanup.assert_called_once()
        driver.checkpoints.after_save.assert_not_called()
        path = (self.output / "checkpoints" / "step_00000003").resolve()
        manifest = json.loads(self.result.read_text(encoding="utf-8"))
        self.assertEqual(manifest, dict(step=3, steps=10, checkpoint=str(path)))
        self.assertFalse((self.output / "export").exists())
        self.assertTrue((path / "ema.safetensors").exists())
        self.request.unlink()
        self.result.unlink()
        new = fixture(self.output)
        new.parts.trainable.proj.data.zero_()
        new.parts.ema.proj.data.zero_()
        new.parts.bundle.optimizer.state.clear()
        new.rng.manual_seed(400)
        random.random()
        np.random.rand()
        torch.rand(10)
        restored = TrainState()

        def fake_resume(config):
            self.assertEqual(config, dict(self.config, RESUME=str(path)))
            manager = new.checkpoints
            new.parts.restore(manager.load(manager.resolve(config["RESUME"])), restored)
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_global))
            self.assertTrue(torch.equal(expected_rng, new.rng.get_state()))
            self.assertEqual(random.getstate(), expected_python)
            np.testing.assert_array_equal(np.random.get_state()[1], expected_numpy[1])
            self.assertEqual(next(iter(new.parts.loader)), 6)
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_global))
            return restored

        with (
            patch.dict(os.environ, {**self.env, "KM_RESUME_FILE": str(path)}),
            patch.object(entry, "run", fake_resume),
        ):
            formal_pause.install()
            self.assertIs(entry.run(self.config), restored)
        self.assertEqual(self.config["RESUME"], "")
        self.assertFalse(self.result.exists())
        self.assertEqual(
            (restored.step, restored.samples, restored.tokens), (3, 8, 720)
        )
        self.assertEqual((restored.joint_sq, restored.text_tokens), (12, 10))
        self.assertEqual(new.feedback.state(), driver.feedback.state())
        self.assertAlmostEqual(
            new.parts.bundle.lr, 0.75 * new.parts.bundle.schedule.get_last_lr()[0]
        )
        self.assertEqual(new.parts.bundle.scaler.scale.item(), 128)
        self.assertTrue(
            torch.equal(new.parts.trainable.proj, driver.parts.trainable.proj)
        )
        self.assertTrue(torch.equal(new.parts.ema.proj, driver.parts.ema.proj))
        moments = new.parts.bundle.optimizer.state[new.parts.trainable.proj]
        self.assertEqual(moments["step"].item(), 3)
        self.assertEqual(moments["exp_avg"].tolist(), [1.0, 0.5])
        self.assertEqual(moments["exp_avg_sq"].tolist(), [1.5, 0.25])
        # Cross two feedback windows after resume, including a rate change.
        for loss, grad in [(2.2, 0.55)] + [(4.0, 1.2)] * 4:
            self.assertEqual(
                driver.feedback.observe(loss, grad, True),
                new.feedback.observe(loss, grad, True),
            )
            self.assertEqual(new.feedback.state(), driver.feedback.state())
        self.assertLess(new.feedback.factor, 0.75)

    def test_fused_plan_reuses_the_restored_torch_moments(self):
        import fused_update

        driver = fixture(self.output)
        group = driver.parts.bundle.optimizer.param_groups[0]
        group.update(fused=True, betas=(0.9, 0.95))
        path = formal_pause._save(driver, TrainState(step=3))
        recovered = fixture(self.output)
        bundle = recovered.parts.bundle
        opt = bundle.optimizer
        opt.param_groups[0].update(fused=True, betas=(0.9, 0.95))
        opt.state.clear()
        report = {}
        fused_update.connect(bundle, 1.0, report)
        self.assertNotIn("reason", report)
        recovered.parts.restore(recovered.checkpoints.load(path), TrainState())
        # Exercise address lookup without creating a device table or launching.
        plan = object.__new__(fused_update.Plan)
        plan.opt, plan.group = opt, opt.param_groups[0]
        param, moment, squares, step = plan.addresses()
        self.assertIs(param, recovered.parts.trainable.proj)
        self.assertIs(moment, opt.state[param]["exp_avg"])
        self.assertEqual(moment.tolist(), [1.0, 0.5])
        self.assertEqual(squares.tolist(), [1.5, 0.25])
        self.assertEqual(step.item(), 3)

    def test_policy_saved_by_periodic_checkpoint_and_restored_after_rebuild(self):
        opts = dict(dynamic=True, reserve_mib=1024)
        ctrl = live_memory.Controller(opts, {})
        ctrl.workspace, ctrl.per, ctrl.frozen = 0.75, 140, True
        ctrl.ring = SimpleNamespace(n_slots=4)
        driver = formal_pause._watch(fixture(self.output, every=2), self.request, ctrl)
        self.request.touch()
        with self.assertRaises(formal_pause._Paused) as caught:
            driver.runner.run(TrainState(step=4), None)
        path = caught.exception.result["checkpoint"]
        expected = ctrl.state_dict()
        self.assertEqual(
            json.loads((Path(path) / "state.json").read_text())["kohaku_memory"],
            expected,
        )
        resumed = live_memory.Controller(opts, {})
        with (
            patch.dict(os.environ, {**self.env, "KM_RESUME_FILE": path}),
            patch.object(entry, "run", lambda _: None),
        ):
            formal_pause.install(resumed)
            entry.run(self.config)
        self.assertEqual(resumed.resuming, expected)
        resumed.per = 140
        resumed.ring = SimpleNamespace(n_slots=6)
        with patch.object(resumed, "adjust") as resize:
            resumed._resume(4)
        self.assertEqual(resize.call_args.args[:2], (4, 4))
        self.assertTrue(resumed.frozen)
        self.assertEqual(resumed.workspace, 0.75)
        self.assertIsNone(resumed.resuming)

    def test_controller_will_not_blindly_grow_or_apply_int8_size_to_bf16(self):
        ctrl = live_memory.Controller(dict(dynamic=True, reserve_mib=1024), {})
        ctrl.ring = SimpleNamespace(n_slots=4)
        ctrl.per = 160
        for slots, per in [(7, 160), (2, 80)]:
            ctrl.load_state_dict(
                dict(workspace=0.8, slots=slots, per=per, frozen=False)
            )
            with patch.object(ctrl, "adjust") as resize:
                ctrl._resume(5)
            resize.assert_not_called()
            self.assertEqual(ctrl.last, 5)
        with self.assertRaises(ValueError):
            ctrl.load_state_dict(dict(workspace=float("nan")))

    def test_layer_plan_passes_controller_and_report_records_pause_step(self):
        import engine_plus

        from kohakumoss.training.drivers import native

        plan = dict(runtime=dict(reserve_mib=512, max_tokens=128))
        (self.root / "layer_plan.json").write_text(json.dumps(plan))
        state = TrainState(step=6)
        with (
            patch.object(native.NativeDriver, "run_group"),
            patch.object(
                native,
                "finish_step",
                side_effect=formal_pause._Paused(state, 10, self.root),
            ),
            patch.object(engine_plus.atexit, "register") as register,
        ):
            ctrl = layer_plan.install(self.root)
            self.assertIsInstance(ctrl, live_memory.Controller)
            with self.assertRaises(formal_pause._Paused):
                native.finish_step(state, None, None, None, None, None)
            register.call_args.args[0]()
        self.assertEqual(
            json.loads((self.root / "runtime.json").read_text())["step"], 6
        )

    def test_metrics_start_with_previously_completed_work_excluded(self):
        from kohakumoss.parallel.telemetry.report import COUNTS, RankReport
        from kohakumoss.training.callbacks.monitor import Throughput
        from kohakumoss.training.callbacks.transfer import TransferStats

        perf = object.__new__(Throughput)
        rank = object.__new__(RankReport)
        rank.mark = dict.fromkeys(COUNTS, 0)
        transfer = TransferStats(1, [])
        runner = SimpleNamespace(ordered=[perf, rank, transfer])
        previous = dict(
            step=2, tokens=1080, samples=6, joint_sq=235224, text_tokens=108
        )
        formal_pause._resume_counters(runner, previous)
        self.assertEqual(perf.mark, (1080, 6, 235224, 108, 2))
        self.assertEqual(rank.mark, previous)
        self.assertEqual(rank.t0, perf.t0)
        self.assertEqual(transfer.step0, 2)

    def test_rms_norm_fix_is_local_and_preserves_explicit_backend_choices(self):
        from kohakumoss_kernels.backends.compile.choice import (
            KernelOrCompile,
            shape_key,
        )

        kernel = Mock()
        choice = KernelOrCompile("triton", "rms_norm_mod", kernel, shape_key)
        choice.bound[("existing",)] = cached = Mock()
        live = SimpleNamespace(fn=choice, backend="triton")
        other = SimpleNamespace(fn=choice, backend="triton")
        ops = SimpleNamespace(rms_norm_mod=live, gated_residual=other)
        owner = SimpleNamespace(model=SimpleNamespace(ops=ops))
        formal_pause._stable_norm(owner)
        self.assertIs(live.fn, kernel)
        self.assertIs(other.fn, choice)
        self.assertIsNone(choice.pinned)
        self.assertIs(choice.bound[("existing",)], cached)
        live.fn, live.backend = choice, "eager"
        formal_pause._stable_norm(owner)
        self.assertIs(live.fn, choice)
        live.backend = "triton"
        choice.bind("compile")
        formal_pause._stable_norm(owner)
        self.assertIs(live.fn, choice)
        self.assertEqual(choice.pinned, "compile")

    def test_scheduled_checkpoint_reused_and_keep_last_respected(self):
        driver = formal_pause._watch(fixture(self.output, every=2), self.request)
        state = TrainState(step=2)
        driver.runner.run(state, None)
        self.request.touch()
        state.step = 4
        with self.assertRaises(formal_pause._Paused):
            driver.runner.run(state, None)
        self.assertEqual(driver.checkpoints.after_save.call_count, 2)
        self.assertEqual(
            [p.name for p in driver.checkpoints.root.iterdir()], ["step_00000004"]
        )

    def test_not_requested_or_last_step_runs_normally(self):
        driver = formal_pause._watch(fixture(self.output), self.request)
        driver.runner.run(TrainState(step=1), None)
        self.request.touch()
        driver.runner.run(TrainState(step=10), None)
        self.assertFalse(driver.checkpoints.root.exists())
        self.assertFalse(self.result.exists())

    def test_native_save_skipped_is_not_success(self):
        driver = formal_pause._watch(fixture(self.output), self.request)
        self.request.touch()
        exporter = driver.checkpoints.after_save
        with patch.object(driver.checkpoints, "save", return_value=None):
            with self.assertRaises(OSError):
                driver.runner.run(TrainState(step=3), None)
        self.assertIs(exporter, driver.checkpoints.after_save)
        self.assertFalse(self.result.exists())

    def test_checkpoint_must_be_complete_nonterminal_and_belong_to_run(self):
        driver = fixture(self.output)
        state = TrainState(step=3)
        path = formal_pause._save(driver, state)
        root = path.parent
        with self.assertRaises(ValueError):
            formal_pause._verify(path, self.root, 10)
        with self.assertRaises(ValueError):
            formal_pause._verify(path, root, 3)
        with self.assertRaises(ValueError):
            formal_pause._verify(path, root, 10, expected=5)
        (path / "ema.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "ema.safetensors"):
            formal_pause._verify(path, root, 10, ema=True)
        (path / "optim.pt").unlink()
        with self.assertRaisesRegex(ValueError, "optim.pt"):
            formal_pause._verify(path, root, 10)
        other = fixture(self.output)
        with self.assertRaises(FileExistsError):
            formal_pause._save(other, state)

    def test_failed_result_replace_keeps_old_marker_and_no_tempfile(self):
        self.result.write_text("old")
        with patch.object(Path, "replace", side_effect=OSError("test")):
            with self.assertRaises(OSError):
                formal_pause._commit(self.result, {"step": 3})
        self.assertEqual(self.result.read_text(), "old")
        self.assertEqual(list(self.root.iterdir()), [self.result])

    def test_tail_uses_absolute_resume_step(self):
        from precision_stream import PrecisionStream

        stream = PrecisionStream(dict(tail_pct=20), None, {})
        stream.stream = object()
        owner = SimpleNamespace(steps=10)
        with patch.object(stream, "promote") as promote:
            stream.before(owner, 7)
            promote.assert_not_called()
            stream.before(owner, 8)
            stream.before(owner, 9)
            promote.assert_called_once()
        late = PrecisionStream(dict(tail_pct=20), None, {})
        late.stream = object()
        with patch.object(late, "promote") as promote:
            late.before(owner, 9)
            promote.assert_called_once()
            self.assertEqual(late.report["switchedAt"], 9)
            self.assertEqual(late.report["int8Steps"], 8)
            self.assertEqual(late.report["denseSteps"], 1)
            late.after()
            self.assertEqual(late.report["denseSteps"], 2)


if __name__ == "__main__":
    unittest.main()
