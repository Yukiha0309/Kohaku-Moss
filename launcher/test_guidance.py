"""Read-only UI estimates, historical evidence and live counters (CPU only)."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import core
import guidance as g


class Slots(unittest.TestCase):
    def test_buffer_counts(self):
        for method, n, result in (
            ("ring", 35, (33, 2, 7)),
            ("ring", 2, (0, 2, 40)),
            ("ring", 42, (42, 0, 0)),
            ("ring", 44, (42, 0, 0)),
            ("off", None, (42, 0, 0)),
            ("swap", 35, (0, 35, 7)),
        ):
            row = g.split_slots(42, method, n)
            self.assertEqual((row["kept"], row["rotating"], row["outside"]), result)
            self.assertEqual(row["slots"], sum(result[:2]))
        self.assertNotIn("slots", g.split_slots(42, "ring", None))
        self.assertNotIn("slots", g.split_slots(42, "ring", 0))
        self.assertNotIn("slots", g.split_slots(-1, "off", None))

    def setUp(self):
        self.form = core.defaults(
            dict(
                stream_resident="35",
                stream_override="ring",
                slot_plan="fixed",
                protect="off",
                algorithm="lora",
                memory="balanced",
                dim="32",
                batching="tokens",
                max_tokens="4096",
                reserve_mib="1024",
            )
        )
        self.device = {"total": 12288, "used": 1024}
        self.reader = Mock()
        self.reader.detect.return_value = SimpleNamespace(
            depth=42, dim=2048, ffn=4096, name="example"
        )
        self.reader.manual.return_value = True
        self.reader.memory_estimate.return_value = 33, 10 * g.GIB
        p = patch.object(g, "_reader", return_value=self.reader)
        p.start()
        self.addCleanup(p.stop)

    def test_manual_and_pressure(self):
        v = g.residency(self.form, self.device, 312)
        self.assertEqual(
            (v["slots"], v["suggested"], v["risk"], v["caption"]),
            (35, 33, "tight", 312),
        )
        self.assertTrue(v["canApply"])
        self.assertEqual(
            g.residency(self.form, dict(self.device, used=4096))["risk"], "over"
        )
        self.assertNotIn("usage", g.residency(self.form, {}))
        self.assertNotIn(
            "slots", g.residency(dict(self.form, stream_resident="1"), self.device)
        )
        self.reader.detect.return_value = None
        self.assertNotIn("slots", g.residency(self.form, self.device))

    def test_dynamic_uses_training_budget_and_cap(self):
        for plan in ("dynamic", "joint"):
            v = dict(self.form, slot_plan=plan, stream_resident="5")
            result = g.residency(v, self.device)
            self.assertEqual(result["slots"], 5)
            self.assertFalse(result["canApply"])
            self.assertNotIn("slots", g.residency(v, {}))
            self.assertIn("不足", g.residency(v, dict(self.device, used=12100))["note"])
            self.assertEqual(v["stream_resident"], "5")

    def test_profile_and_all_weights(self):
        self.reader.manual.return_value = False
        self.assertEqual(g.residency(self.form, self.device)["slots"], 16)
        for profile, slots in (("low", 4), ("minimal", 2), ("speed", 42)):
            self.assertEqual(
                g.residency(dict(self.form, memory=profile), self.device)["slots"],
                slots,
            )
        self.assertNotIn(
            "slots", g.residency(dict(self.form, memory="auto"), self.device)
        )
        self.assertEqual(
            g.residency(dict(self.form, algorithm="full"), self.device)["rotating"], 16
        )


class Guide(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rank = self.root / "ranks" / "rank0.jsonl"
        self.rank.parent.mkdir()
        self.cfg = dict(
            STEPS=30,
            MEMORY_PROFILE="balanced",
            SAMPLE_EVERY=10,
            SAMPLE_PROMPTS=["a", "b"],
            SAMPLE_AT_START=True,
        )
        self.save("config.json", self.cfg)

    def save(self, name, data):
        file = self.root / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(json.dumps(data), encoding="utf8")

    def add(self, step, span, samples):
        with self.rank.open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(step=step, steps=span, samples=samples)) + "\n")

    def test_checkpoint_measurements_and_log(self):
        self.save("checkpoints/step_00000010/state.json", dict(step=10, samples=19))
        self.save(
            "checkpoints/step_00000020.partial/state.json", dict(step=20, samples=38)
        )
        self.save("checkpoints/step_00000030/state.json", dict(step=29, samples=57))
        (self.root / "log.txt").write_text(
            "[scan.runner] [INFO] catalog: 8 images (8 from cache)\n"
            "[training.entry] [INFO] training memory plan: balanced\n"
            "  base_precision   int8\n  stream           ring\n  stream_resident  35\n  (11 defaults hidden)\n",
            encoding="utf8",
        )
        result = core.summary(self.root, detail=True)["guide"]
        self.assertEqual(
            (
                result["images"],
                result["total"],
                result["measuredStep"],
                result["source"],
            ),
            (8, 19, 10, "检查点"),
        )
        self.assertEqual(
            (result["residency"]["slots"], result["residency"]["basis"]),
            (35, "训练日志"),
        )
        self.assertEqual(result["sampling"], dict(every=10, prompts=2, baseline=True))
        self.assertNotIn("guide", core.summary(self.root))

    def test_incremental_windows_and_partial_writes(self):
        t = g.RunGuide(self.root)
        self.add(1, 1, 1)
        self.add(10, 9, 17)
        self.assertEqual(t.snapshot()["total"], 18)
        row = json.dumps(dict(step=20, steps=10, samples=25))
        with self.rank.open("a", encoding="utf8") as f:
            f.write(row[:6])
        self.assertEqual(t.snapshot()["total"], 18)
        with self.rank.open("a", encoding="utf8") as f:
            f.write(row[6:] + "\n")
        self.assertEqual(t.snapshot()["total"], 43)
        self.add(26, 5, 10)
        self.assertEqual(t.snapshot()["measuredStep"], 20)
        self.assertEqual(t.snapshot()["total"], 43)
        self.rank.write_text("", encoding="utf8")
        self.add(1, 1, 2)
        self.assertEqual(t.snapshot()["total"], 2)

    def test_seed_counter_and_dynamic_actual(self):
        self.save("checkpoints/step_00000010/state.json", dict(step=10, samples=19))
        self.add(10, 10, 19)
        self.add(20, 10, 24)
        t = g.RunGuide(self.root)
        rt = dict(memory=dict(current=22, depth=36))
        live = t.snapshot(rt)
        self.assertEqual(live["total"], 43)
        self.assertEqual(live["residency"]["kept"], 20)
        self.assertEqual(live["residency"]["outside"], 14)
        self.assertEqual(live["residency"]["basis"], "实时调度")
        self.assertEqual(t.snapshot(rt, final=True)["residency"]["basis"], "运行记录")

    def test_final_state_and_no_dataset_guess(self):
        self.save("ranks/summary.json", {"job": {"world": 2}})
        self.add(1, 1, 4)
        t = g.RunGuide(self.root, dict(self.cfg, DATASETS=["a", "b"]))
        log = self.root / "desktop_training.log"
        log.write_text(
            "[scan.runner] catalog: 9 images\nReturn value: TrainState(step=30, tokens=100, samples=75)\n",
            encoding="utf8",
        )
        self.assertEqual(t.snapshot()["total"], 0)
        result = t.snapshot(final=True)
        self.assertEqual(
            (result["total"], result["images"], result["source"]), (75, 0, "训练日志")
        )
        self.assertEqual(result["residency"]["basis"], "按原配置推算")

    def test_new_round_and_missing_logs(self):
        t = g.RunGuide(self.root)
        self.assertEqual(t.snapshot()["stamp"], "")
        f = self.root / "samples" / "step_00000000"
        f.mkdir(parents=True)
        old = t.snapshot()["stamp"]
        self.assertIn(f.name, old)
        grid = f.parent / "grid.png"
        grid.write_bytes(b"partial")
        partial = t.snapshot()["stamp"]
        grid.write_bytes(b"complete")
        self.assertNotEqual(t.snapshot()["stamp"], partial)
        (f.parent / "step_00000010").mkdir()
        self.assertNotEqual(t.snapshot()["stamp"], old)
        self.assertIsNone(g.safe_snapshot(None))
        self.assertIsNone(
            g.safe_snapshot(
                g.tracker_for(self.root, dict(self.cfg, MEMORY_OVERRIDES=1))
            )
        )

    def test_allowed_run_only(self):
        import bridge

        with (
            patch.object(bridge, "STATE", self.root),
            patch.object(bridge, "folders", return_value=[self.root.resolve()]),
        ):
            result = bridge.main(dict(action="sampleIndex", path=str(self.root)))
            self.assertEqual(result["count"], 0)
            empty = dict(step=0, name="000.png")
            strip = dict(action="sampleImages", path=str(self.root), strip=[empty] * 8)
            self.assertEqual(len(bridge.main(strip)), 8)
            with self.assertRaises(ValueError):
                bridge.main(dict(strip, strip=[empty] * 9))
            for action in ("sampleImages", "sampleIndex", "detail"):
                with self.assertRaisesRegex(ValueError, "记录不存在"):
                    bridge.main(dict(action=action, path=str(self.root.parent)))


if __name__ == "__main__":
    unittest.main()
