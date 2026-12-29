"""Fast, isolated regression tests. No model, GPU, or current launcher state required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import adaptive
import bridge
import cache_ops
import core
import layer_plan
import mixed_precision
from training_eta import TrainingETA


class Timing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)
        self.clock = TrainingETA(self.dest, {"STEPS": 1220, "SAMPLE_EVERY": 300}, 100)

    def point(self, step, seconds, stamp, now=None):
        return self.clock.estimate(
            {"step": step, "step_time": seconds, "time": stamp},
            stamp if now is None else now,
        )

    def test_early_repeat_and_preview_correction(self):
        self.assertIsNone(self.point(1, 8, 108))
        self.assertIsNone(self.point(1, 8, 108, 109))
        x = self.point(10, 2, 126)
        self.assertEqual(
            (x["remaining"], x["samplesLeft"], x["sampleSeconds"]), (2420, 4, 0)
        )
        self.assertEqual(self.point(10, 2, 126, 132)["remaining"], 2414)
        (self.dest / "log.txt").write_text(
            "[inference.pipeline] [INFO] generate: 4 image(s) in 97.35 s\n",
            encoding="utf8",
        )
        for step in (270, 280, 290, 300):
            self.point(step, 1.75, 100 + step * 2)
        x = self.point(310, 11.79, 717)
        self.assertEqual(x["secondsPerStep"], 1.75)
        self.assertEqual((x["remaining"], x["samplesLeft"]), (1885, 3))
        x = self.point(1200, 1.75, 2222)
        self.assertEqual(x["samplesLeft"], 0)
        self.assertIsNone(self.point(1220, 1.75, 2257))

    def test_resume_stale_slider_and_invalid(self):
        self.assertIsNone(self.point(20, 1, 75, 110))
        for t in [None, 0, float("nan"), -1]:
            self.assertIsNone(self.point(21, t, 114))
        self.assertIsNone(self.point(22, 1, 116))
        self.assertEqual(self.point(23, 1, 117)["remaining"], 1197)
        self.assertIsNone(self.point(23, 1, 117, 300))
        clock = TrainingETA(self.dest, {}, started=10)
        self.assertIsNone(clock.estimate(dict(step=2, steps=30, step_time=9), 20))
        self.assertEqual(
            clock.estimate(dict(step=4, steps=30, step_time=2), 24)["remaining"], 52
        )

    def test_during_first_sample(self):
        (self.dest / "log.txt").write_text(
            "[inference.pipeline] [INFO] sampling 4 image(s) in 2 batch(es)\n",
            encoding="utf8",
        )
        self.point(280, 1.7, 100)
        x = self.point(290, 1.7, 117, 200)
        self.assertTrue(x["sampling"])
        self.assertEqual(x["sampleSeconds"], 0)


class Offline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)
        p = self.dest / "diffusion_models"
        p.mkdir()
        self.model = p / "example.safetensors"
        self.model.write_bytes(b"test")
        self.v = core.defaults(
            dict(
                dataset=tmp.name,
                weights=tmp.name,
                output=tmp.name,
                cache="offline",
                train_text_refiner="False",
                transformer=self.model.name,
                stream_override="ring",
                base_precision="int8",
                precision="bf16",
                protect="adaptive2",
                slot_plan="joint",
                int8_compute="off",
            )
        )
        self.ready = self.cache()
        for module, key, value in [
            (bridge, "progress", None),
            (bridge, "check_stop", None),
            (layer_plan, "slots", dict(depth=42, n=8)),
            (mixed_precision, "original_model", {}),
        ]:
            p = patch.object(module, key, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    @staticmethod
    def cache(latents=0, text=0, bad=0):
        return dict(
            images=61,
            subset=16,
            workload="stable",
            latents=dict(missing=latents, bad=bad),
            text=dict(missing=text, bad=0),
        )

    def test_validation_never_trains_or_calibrates(self):
        with (
            patch.object(cache_ops, "inspect", side_effect=AssertionError),
            patch.object(bridge, "prepare_adaptive", side_effect=AssertionError),
            patch.object(bridge, "run_stage") as run,
        ):
            r = bridge.worker(dict(action="validate", form=self.v), self.dest)
        self.assertTrue(r["calibration"])
        self.assertEqual([c.args[2] for c in run.call_args_list], ["validate"])
        self.assertFalse((self.dest / "layer_plan.json").exists())

    def test_fill_does_not_request_a_training_plan(self):
        for cold, stages in [
            (self.cache(61, 62), ["validate", "cache_latents", "cache_text"]),
            (self.cache(0, 1), ["validate", "cache_text"]),
            (self.ready, []),
        ]:
            with (
                patch.object(cache_ops, "inspect", side_effect=[cold, self.ready]),
                patch.object(layer_plan, "plan", side_effect=AssertionError),
                patch.object(bridge, "run_stage") as run,
            ):
                r = bridge.worker(dict(action="fill", form=self.v), self.dest)
                self.assertEqual(r["type"], "fill")
                self.assertEqual([c.args[2] for c in run.call_args_list], stages)

    def test_auto_fills_before_calibration_and_reuses_result(self):
        report = dict(key="key", rows=[], depth=42)
        with (
            patch.object(
                cache_ops,
                "inspect",
                side_effect=[self.cache(61, 62), self.ready, self.ready],
            ) as inspect,
            patch.object(bridge, "run_stage") as run,
            patch.object(adaptive, "signature", return_value="key"),
            patch.object(adaptive, "validate_rows"),
            patch.object(bridge, "read", return_value=report),
        ):
            v = bridge.prepare_adaptive(self.v, self.dest, "train", False)
        self.assertEqual(v["_calibration"], report)
        self.assertEqual(
            [c.args[2] for c in inspect.call_args_list],
            ["fill", "audit", "calibration"],
        )
        self.assertEqual(
            [c.args[2] for c in run.call_args_list],
            ["validate", "cache_latents", "cache_text"],
        )

    def test_skip_and_corrupt_cache_never_auto_write(self):
        with (
            patch.object(bridge, "run_stage", side_effect=AssertionError),
            patch.object(cache_ops, "inspect", return_value=self.cache(1)),
        ):
            with self.assertRaisesRegex(ValueError, "补全"):
                bridge.prepare_adaptive(
                    dict(self.v, cache_action="skip"), self.dest, "train", False
                )
        with (
            patch.object(cache_ops, "inspect", return_value=self.cache(bad=1)),
            patch.object(bridge, "run_stage", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, "损坏"):
                bridge.prepare_adaptive(self.v, self.dest, "plan", False)

    def test_lora_plus_is_opt_in_and_isolated(self):
        self.assertNotIn("LORAPLUS_RATIO", core.config(self.v)[0])
        for k in ("2", "4", "8", "16"):
            cfg, _ = core.config(dict(self.v, loraplus_ratio=k))
            self.assertEqual(cfg["LORAPLUS_RATIO"], int(k))
        for bad in [
            dict(loraplus_ratio="nan"),
            dict(optimizer="muon"),
            dict(opt_fuse="verified"),
        ]:
            with self.assertRaisesRegex(ValueError, "LoRA"):
                core.config({**self.v, "loraplus_ratio": "2", **bad})

    def test_pair_is_opt_in_and_only_accepts_paired_lora(self):
        self.assertIn("kohaku_pair", core.optimizer_choices())
        self.assertNotIn("kohaku_pair", core.presets.OPTIMIZERS)
        self.assertEqual(core.defaults()["optimizer"], "adamw")
        v = dict(self.v, optimizer="kohaku_pair", memory="low")
        cfg, _ = core.config(v)
        self.assertEqual(cfg["OPTIMIZER"], "kohaku_pair.build")
        self.assertEqual(cfg["MEMORY_OVERRIDES"]["optim_state"], "gpu")
        self.assertIs(cfg["MEMORY_OVERRIDES"]["fused_step"], False)
        self.assertEqual(cfg["MEMORY_OVERRIDES"]["stream"], "ring")
        self.assertEqual(v["optimizer"], "kohaku_pair")
        for bad in [
            dict(algorithm="dora"),
            dict(algorithm="full"),
            dict(loraplus_ratio="2"),
            dict(step_sync="deferred"),
            dict(optimizer="kohaku_pair.build"),
            dict(optimizer="untrusted.module"),
            dict(opt_fuse="verified"),
            dict(lr_control="feedback"),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                core.config({**v, **bad})

    def test_pair_profile_roundtrip_and_stable_fallback(self):
        with patch.object(core, "PROFILE", self.dest / "profile.json"):
            original = dict(self.v, optimizer="kohaku_pair")
            core.save_profile(original)
            saved = core.read(core.PROFILE)["form"]
            self.assertEqual(saved["optimizer"], "adamw")
            self.assertNotIn("pair_demo", core.defaults(saved))
            self.assertEqual(original["optimizer"], "kohaku_pair")
            self.assertEqual(core.settings()["optimizer"], "kohaku_pair")
            with patch.object(core, "optimizer_choices", return_value=["adamw"]):
                self.assertEqual(core.settings()["optimizer"], "adamw")
            core.save_profile(dict(self.v, optimizer="muon"))
            self.assertEqual(core.settings()["optimizer"], "muon")
            self.assertNotIn("pair_demo", core.read(core.PROFILE)["form"])

    def test_compressed_optimizers_keep_gpu_ownership_with_ring(self):
        for opt in ("adamw8bit", "adamw8bit_kernel", "adamw16", "muon"):
            cfg, _ = core.config(dict(self.v, optimizer=opt, memory="low"))
            self.assertEqual(cfg["MEMORY_OVERRIDES"]["stream"], "ring")
            self.assertEqual(cfg["MEMORY_OVERRIDES"]["optim_state"], "gpu")
            if opt == "muon":
                self.assertIs(cfg["MEMORY_OVERRIDES"]["fused_step"], False)
        self.assertNotIn("optim_state", core.config(self.v)[0]["MEMORY_OVERRIDES"])

    def test_real_upstream_lora_plus_schedule_and_resume(self):
        import torch

        from kohakumoss.adapters.train.groups import build
        from kohakumoss.training.optim.optimizers.factory import build_adamw
        from kohakumoss.training.optim.schedule import build_schedule

        v = dict(
            self.v,
            loraplus_ratio="2",
            lr="0.0001",
            steps="100",
            warmup="5",
            schedule="cosine",
        )
        cfg, _ = core.config(v)
        down, up = [torch.nn.Parameter(torch.zeros((2, 2))) for _ in range(2)]
        groups = build(
            [
                ("a", "lora_down.weight", down, ("lora_up",)),
                ("b", "lora_up.weight", up, ("lora_up",)),
            ],
            float(v["lr"]),
            0.0,
            "moss",
            False,
            cfg["LORAPLUS_RATIO"],
        )
        opt = build_adamw(
            groups, torch.device("cpu"), float(v["lr"]), (0.9, 0.999), 1e-8
        )
        schedule = build_schedule(opt, cfg["SCHEDULE"], int(v["steps"]))
        self.assertEqual(len(opt.param_groups), 2)
        for _ in range(24):
            down.grad, up.grad = torch.ones_like(down), torch.ones_like(up)
            opt.step()
            schedule.step()
            a, b = [g["lr"] for g in opt.param_groups]
            self.assertAlmostEqual(b, a * 2)
        self.assertGreater(a, 0.0)
        self.assertAlmostEqual(
            float(up.detach()[0, 0]), 2 * float(down.detach()[0, 0]), places=7
        )
        checkpoint = schedule.state_dict()
        schedule.step()
        schedule.load_state_dict(checkpoint)
        self.assertEqual([g["lr"] for g in opt.param_groups], [a, b])


if __name__ == "__main__":
    unittest.main()
