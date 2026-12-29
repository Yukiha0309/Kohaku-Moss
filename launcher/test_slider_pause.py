"""CPU-only snapshot and recovery regressions using tiny synthetic optimizer states."""

import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import slider_pause as pause
import slider_train as training
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


class PauseRecovery(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name) / "测试"
        self.folder.mkdir()
        self.flag = self.folder / "pause"
        self.result = self.folder / "paused.json"
        self.flags = patch.dict(
            os.environ,
            KM_PAUSE_FILE=str(self.flag),
            KM_PAUSE_RESULT=str(self.result),
            KM_RESUME_FILE="",
        )
        self.flags.start()
        self.addCleanup(self.flags.stop)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(random.setstate, random.getstate())
        self.plan = dict(
            mode="text",
            size=32,
            steps=19,
            seed=373,
            trajectory=3,
            rows=[{}, {}, {}],
            anchors=["house", "tree"],
            staging="first",
        )

    def session(self, seed_offset=0):
        plan = self.plan
        seed = plan["seed"]
        model = torch.nn.Sequential(torch.nn.Linear(5, 3), torch.nn.Linear(3, 3))
        bank = training.ConceptAxis(model, ["0", "1"], 2, seed + seed_offset, "cpu")
        self.addCleanup(bank.close)
        opt = torch.optim.AdamW(bank.params(), lr=1e-4, weight_decay=0.0, foreach=False)
        # Seeded order must always start at position zero, as in the training process.
        order = training.schedule(len(plan["rows"]), plan["steps"], seed)
        data = SimpleNamespace(
            noise=torch.Generator().manual_seed(seed + seed_offset),
            rng=random.Random(seed + 1 + seed_offset),
            states={},
            anchor_index=list(range(len(plan["anchors"]))),
        )
        if data.anchor_index:
            data.anchor_noise = torch.Generator().manual_seed(
                (seed ^ 0xA1C00) + seed_offset
            )
            data.anchor_order = training.schedule(
                len(data.anchor_index), plan["steps"], seed ^ 0xC0FFEE
            )
        return bank, opt, data, order

    def simulate(self, session, count):
        # Prescribe synthetic gradients. No backbone, samples, or GPU are needed.
        bank, opt, data, order = session
        rows = []
        for _ in range(count):
            i, visit = next(order)
            rows.append((i, visit))

            def point(key, step, rng):
                t = step % self.plan["trajectory"]
                x = data.states.pop(key) if t else torch.randn(4, 128, generator=rng)
                if t + 1 != self.plan["trajectory"]:
                    data.states[key] = x * 0.9
                return x.sum().item()

            if self.plan["mode"] == "text":
                scalar = point(i, visit, data.noise)
            else:
                scalar = torch.randn(4, 128, generator=data.noise).sum().item()
            if data.anchor_index:
                index, v = next(data.anchor_order)
                rows[-1] += (index, v)
                scalar += point(("anchor", index), v, data.anchor_noise)
            scalar += random.random() + data.rng.uniform(0.05, 0.98)
            for p in bank.params():
                p.grad = torch.randn_like(p) * scalar
            opt.step()
        return rows

    def checkpoint(self, session, step):
        self.flag.touch()
        self.assertTrue(
            pause.pause_if_requested(self.plan, self.folder, step, *session[:3])
        )
        self.flag.unlink()
        result = json.loads(self.result.read_text(encoding="utf-8"))
        self.assertEqual(set(result), {"step", "steps", "checkpoint"})
        self.assertEqual(result["step"], step)
        self.assertEqual(result["steps"], self.plan["steps"])
        path = Path(result["checkpoint"])
        self.assertEqual(path.parent, self.folder / "checkpoints")
        self.assertTrue(path.is_absolute() and path.is_file())
        self.assertEqual(path.suffix, ".safetensors")
        self.assertFalse(list(self.folder.rglob("*.tmp")))
        os.environ["KM_RESUME_FILE"] = str(path)
        return path

    def restore(self, session, **overrides):
        plan = dict(self.plan, staging="new-temporary-folder", resume_required=True)
        plan.update(overrides)
        return pause.restore_if_requested(plan, self.folder, *session)

    def assert_same(self, x, y):
        for a, b in zip(x[0].params(), y[0].params(), strict=True):
            self.assertTrue(torch.equal(a, b))
            for key in pause.ADAM:
                self.assertTrue(torch.equal(x[1].state[a][key], y[1].state[b][key]))
        self.assertEqual(x[2].states.keys(), y[2].states.keys())
        for key, v in x[2].states.items():
            self.assertTrue(torch.equal(v, y[2].states[key]))
        self.assertEqual(x[2].rng.getstate(), y[2].rng.getstate())
        self.assertTrue(torch.equal(x[2].noise.get_state(), y[2].noise.get_state()))
        if x[2].anchor_index:
            self.assertTrue(
                torch.equal(
                    x[2].anchor_noise.get_state(), y[2].anchor_noise.get_state()
                )
            )

    def test_exact_replay_across_two_restarts(self):
        first = self.session()
        self.simulate(first, 5)
        old = self.checkpoint(first, 5)
        saved = old.read_bytes()
        expected = self.simulate(first, 14)
        second = self.session(99)
        self.assertEqual(self.restore(second), 5)
        actual = self.simulate(second, 6)
        new = self.checkpoint(second, 11)
        self.assertNotEqual(old, new)
        self.assertEqual(saved, old.read_bytes())
        third = self.session(111)
        self.assertEqual(self.restore(third), 11)
        actual += self.simulate(third, 8)
        self.assertEqual(expected, actual)
        self.assert_same(first, third)

    def test_modes_without_anchors_and_joint_with_anchors(self):
        for mode, anchors in (("text", []), ("pairs", []), ("joint", ["one"])):
            with self.subTest(mode=mode):
                self.plan.update(
                    mode=mode, anchors=anchors, trajectory=0 if mode == "pairs" else 3
                )
                a = self.session()
                self.simulate(a, 7)
                self.checkpoint(a, 7)
                expected = self.simulate(a, 12)
                b = self.session(17)
                self.assertEqual(self.restore(b), 7)
                self.assertEqual(expected, self.simulate(b, 12))
                self.assert_same(a, b)

    def test_last_step_or_no_request_never_pauses(self):
        session = self.session()
        self.assertFalse(
            pause.pause_if_requested(self.plan, self.folder, 1, *session[:3])
        )
        self.flag.touch()
        self.assertFalse(
            pause.pause_if_requested(self.plan, self.folder, 19, *session[:3])
        )
        del os.environ["KM_PAUSE_FILE"]
        self.assertFalse(
            pause.pause_if_requested(self.plan, self.folder, 2, *session[:3])
        )
        self.assertFalse(self.result.exists())
        self.assertFalse((self.folder / "checkpoints").exists())
        self.assertEqual(
            pause.restore_if_requested(self.plan, self.folder, *session), 0
        )
        with self.assertRaisesRegex(ValueError, "缺少"):
            self.restore(session)

    def test_bad_signature_corruption_and_foreign_path(self):
        a = self.session()
        self.simulate(a, 1)
        path = self.checkpoint(a, 1)
        with self.assertRaisesRegex(ValueError, "不匹配"):
            self.restore(self.session(), rows=[{"caption": "changed"}, {}, {}])
        os.environ["KM_RESUME_FILE"] = path.name
        with self.assertRaisesRegex(ValueError, "绝对路径"):
            self.restore(self.session())
        external = self.folder / path.name
        external.write_bytes(path.read_bytes())
        os.environ["KM_RESUME_FILE"] = str(external)
        with self.assertRaisesRegex(ValueError, "原任务"):
            self.restore(self.session())
        os.environ["KM_RESUME_FILE"] = str(path)
        blob = bytearray(path.read_bytes())
        blob[-1] ^= 1
        path.write_bytes(blob)
        with self.assertRaisesRegex(ValueError, "损坏"):
            self.restore(self.session())

    def test_reject_malformed_states_even_with_matching_digest(self):
        a = self.session()
        self.simulate(a, 1)
        path = self.checkpoint(a, 1)
        with safe_open(path, framework="pt") as f:
            metadata = f.metadata()
        for field, replacement in (
            ("param.0.down", torch.full((2, 5), float("nan"))),
            ("exp_avg.1.up", torch.zeros(2, 2)),
            ("exp_avg_sq.1.up", -torch.ones(3, 2)),
            ("rng.noise", torch.ones(4, dtype=torch.uint8)),
            ("step.0.down", torch.tensor(0.0)),
        ):
            with self.subTest(field=field):
                data = load_file(path)
                data[field] = replacement
                tmp = path.parent / "mock.tmp"
                save_file(data, tmp, metadata=metadata)
                bad = tmp.with_name(f"step-1-bad-{pause._hash(tmp)}.safetensors")
                tmp.rename(bad)
                os.environ["KM_RESUME_FILE"] = str(bad)
                with self.assertRaises(ValueError):
                    self.restore(self.session())

    def test_failed_retry_rewinds_only_uncommitted_metrics(self):
        a = self.session()
        self.simulate(a, 3)
        self.checkpoint(a, 3)
        history = self.folder / "metrics.jsonl"
        prefix = "".join(json.dumps(dict(step=i)) + "\n" for i in range(1, 4))
        history.write_text(prefix + '{"step":4}\n{"step":', encoding="utf8")
        progress = self.folder / "slider-progress.json"
        progress.write_text('{"step":4}', encoding="utf8")
        self.restore(self.session())
        self.assertEqual(history.read_text(encoding="utf8"), prefix)
        self.assertEqual(json.loads(progress.read_text(encoding="utf8"))["step"], 3)

    def test_interrupted_write_leaves_no_partial_result(self):
        a = self.session()
        self.simulate(a, 1)
        self.flag.touch()
        with (
            patch.object(pause, "save_file", side_effect=OSError("disk")),
            self.assertRaises(OSError),
        ):
            pause.pause_if_requested(self.plan, self.folder, 1, *a[:3])
        self.assertFalse(self.result.exists())
        self.assertFalse(list((self.folder / "checkpoints").iterdir()))


if __name__ == "__main__":
    unittest.main()
