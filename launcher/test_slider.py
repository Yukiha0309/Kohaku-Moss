"""Run with .venv/Scripts/python.exe -B launcher/test_slider.py (no GPU or user files)."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import slider
import slider_train as train
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn


class Plans(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dir = Path(scratch.name)
        self.group = self.dir / "inputs" / "001"
        self.group.mkdir(parents=True)
        for sub, file in (
            ("diffusion_models", "moss_image_base_bf16"),
            ("text_encoders", "qwen3.5_9b_bf16"),
            ("vae", "flux2-vae_small"),
        ):
            (self.dir / sub).mkdir()
            (self.dir / sub / (file + ".safetensors")).touch()
        self.form = dict(
            output=str(self.dir),
            weights=str(self.dir),
            gpu_index="0",
            transformer="moss_image_base_bf16.safetensors",
        )
        self.opts = dict(
            name="画风 01",
            mode="text",
            steps="12",
            rank="4",
            lr="1e-4",
            size="512",
            seed="17",
            trajectory="6",
            scenes="a teapot\n\na boat\na teapot",
            negativeLabel="厚涂",
            positiveLabel="水彩",
            negative="impasto",
            positive="watercolor",
            source=str(self.group.parent),
            fallback="a teapot",
        )

    def plan(self, **updates):
        with patch.object(slider, "backbone_info", return_value=("BF16", 1234)):
            return slider.make_plan(self.form, {**self.opts, **updates})

    def image(self, name="negative", shape=(48, 32), color="red"):
        Image.new("RGB", shape, color).save(self.group / (name + ".png"))

    def test_prompt_composition_and_dedup(self):
        job = self.plan()
        self.assertEqual(len(job["rows"]), 2)
        self.assertEqual(
            job["rows"][0],
            dict(
                caption="a teapot",
                negative="a teapot, impasto",
                positive="a teapot, watercolor",
            ),
        )
        self.assertFalse(Path(job["target"]).exists())
        self.assertFalse(job["vae"])
        self.assertNotIn("a teapot", json.dumps(slider.describe(job)))

    def test_reject_bad_requests(self):
        for spec in (
            dict(name="../other"),
            dict(name="CON.run"),
            dict(name="foo."),
            dict(name="x:y"),
            dict(steps="1"),
            dict(steps="0"),
            dict(steps="1.25"),
            dict(trajectory="1"),
            dict(size=511),
            dict(lr="nan"),
            dict(lr="-1"),
            dict(lr="inf"),
            dict(rank=0),
            dict(rank=1000),
            dict(mode="light"),
            dict(preset="auto"),
            dict(preset=[]),
            dict(negativeLabel="Blue   paint", positiveLabel="blue paint"),
            dict(seed=-1),
            dict(negative="WATERCOLOR"),
            dict(negative=""),
            dict(negativeLabel="水彩"),
            dict(scenes=" \n"),
            dict(split=True),
            dict(split=False),
        ):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                self.plan(**spec)
        self.form["transformer"] = "../test.safetensors"
        with self.assertRaises(ValueError):
            self.plan()

    def test_groups_override_weight_and_prompt_only_for_their_own_scenes(self):
        extra = dict(
            scenes="a studio portrait\na portrait outdoors",
            negative="younger adult",
            positive="older adult",
            weight="0.6",
        )
        plan = self.plan(groups=[extra], weight="1.2")
        self.assertEqual([r["concept"] for r in plan["rows"]], [1, 1, 2, 2])
        self.assertEqual([r["weight"] for r in plan["rows"]], [1.2, 1.2, 0.6, 0.6])
        self.assertEqual(
            plan["rows"][2]["negative"], "a studio portrait, younger adult"
        )
        self.assertEqual(plan["rows"][0]["positive"], "a teapot, watercolor")
        self.assertEqual([g["count"] for g in slider.preview(plan)["groups"]], [2, 2])
        report = slider.describe(plan)
        self.assertEqual(
            (report["groups"], report["total"], report["textPercent"]), (2, 4, 100)
        )
        self.assertNotIn("a studio portrait", json.dumps(report))
        self.assertNotEqual(
            report["signature"], slider.describe(self.plan(groups=[extra]))["signature"]
        )

    def test_conflicting_or_malformed_groups(self):
        extra = dict(scenes="a teapot", negative="watercolor", positive="impasto")
        for bad in [
            dict(groups=[extra]),
            dict(groups=[self.opts]),
            dict(groups={}),
            dict(groups=[None]),
            dict(groups=[dict(extra, scenes="")]),
            dict(groups=[dict(extra, positive=" WaterColor  ")]),
            dict(weight="NaN"),
            dict(weight=0),
            dict(weight="inf"),
            dict(weight=11),
            dict(groups=[dict(extra, weight=-1)]),
            dict(groups=[extra] * 64),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.plan(**bad)

    def test_joint_uses_exact_directory_match_and_real_caption(self):
        self.image()
        self.image("positive", color="blue")
        other = self.group.parent / "B2"
        other.mkdir()
        for name in slider.SIDES:
            src = self.group / (name + ".png")
            (other / src.name).write_bytes(src.read_bytes())
        (other / "caption.txt").write_text("a lamp", encoding="utf-8")
        extra = dict(scenes="b2", negative="deep blue", positive="bright red", weight=2)
        plan = self.plan(mode="joint", textPercent="30", groups=[extra])
        first, second = plan["rows"]
        self.assertEqual(first["negative"], "a teapot, impasto")
        self.assertEqual(second["positive"], "a lamp, bright red")
        self.assertEqual(train.coefficients(plan, second), (0.6, 1.4))
        self.assertEqual(train.coefficients(plan, first), (0.3, 0.7))
        self.assertTrue(plan["vae"])
        result = slider.preview(plan)
        self.assertIn("images", result)
        self.assertEqual(result["groups"][1]["group"], "B2")
        self.assertEqual(result["negative"], first["negative"])
        covered = self.plan(mode="joint", groups=[dict(extra, scenes="001\nB2")])
        self.assertEqual(slider.describe(covered)["groups"], 1)
        self.assertEqual(slider.preview(covered)["groups"][0]["count"], 2)
        for bad in (
            dict(groups=[dict(extra, scenes="absent")]),
            dict(groups=[extra, extra]),
            dict(groups=[dict(extra, scenes="../001")]),
            dict(textPercent=0),
            dict(textPercent=100),
            dict(textPercent="nan"),
            dict(textPercent=5.1),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.plan(mode="joint", **bad)

    def test_anchor_validation_is_optional_and_part_of_confirmation(self):
        old = self.plan()
        off = self.plan(anchorEnabled=False, anchors="a teapot", anchorWeight="nan")
        self.assertEqual(old, off)
        protected = self.plan(
            anchorEnabled=True, anchors="a bench\nA   bench\na garden"
        )
        self.assertEqual(protected["anchors"], ["a bench", "a garden"])
        self.assertEqual(slider.preview(protected)["anchor"], "a bench")
        report = slider.describe(protected)
        self.assertEqual((report["anchors"], report["anchorWeight"]), (2, 0.25))
        self.assertNotIn("a bench", json.dumps(report))
        self.assertNotEqual(report["signature"], slider.describe(old)["signature"])
        for bad in [
            dict(anchors=""),
            dict(anchors="a teapot"),
            dict(anchors="A BOAT, WATERCOLOR"),
            dict(anchors="IMPasto"),
            dict(anchors="x\ny\nz", steps=2),
            dict(anchorWeight="nan"),
            dict(anchorWeight=0),
            dict(anchorWeight=3),
            dict(anchorEnabled="false"),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.plan(**dict(dict(anchors="a bench", anchorEnabled=True), **bad))

    def test_cache_index_and_switching_modes_are_isolated(self):
        self.image()
        self.image("positive", color="blue")
        pairs = self.plan(
            mode="pairs", groups=[{"scenes": "leftover"}], weight=-2, textPercent="nan"
        )
        self.assertEqual(
            train.prompt_index(pairs), (["a teapot"], [{"caption": 0}], [])
        )
        self.assertEqual(train.coefficients(pairs, pairs["rows"][0]), (0, 1))
        joint = self.plan(mode="joint", anchorEnabled=True, anchors="a bench\na gate")
        prompts, entries, kept = train.prompt_index(joint)
        self.assertEqual([prompts[k] for k in kept], ["a bench", "a gate"])
        self.assertEqual(
            [prompts[entries[0][k]] for k in slider.SIDES],
            ["a teapot, impasto", "a teapot, watercolor"],
        )
        self.assertEqual(len(set(prompts)), len(prompts))

    def test_invalid_safetensors_rejected(self):
        with self.assertRaises(ValueError):
            slider.make_plan(self.form, self.opts)

    def test_one_native_adapter_and_no_public_sidecar(self):
        plan = self.plan()
        report = slider.describe(plan)
        self.assertEqual(report["filename"], "画风 01.safetensors")
        self.assertEqual(report["format"], slider.FORMAT)
        self.assertNotIn("split", report)
        self.assertEqual(slider.describe({**plan, "params": 2**20})["mib"], 2.0)

        def stage(cmd, *args):
            if cmd[5] == "train":
                staging = Path(
                    json.loads(Path(cmd[4]).read_text(encoding="utf-8"))["staging"]
                )
                (staging / report["filename"]).write_bytes(b"verified")

        req = dict(slider=self.opts, action="train", confirmed=report["signature"])
        with patch.object(slider, "backbone_info", return_value=("BF16", 1234)):
            result = slider.dispatch(req, self.form, self.dir, stage, lambda: None)
        self.assertEqual(result["files"], {"lora": report["filename"]})
        self.assertEqual(
            [p.name for p in Path(result["target"]).iterdir()], [report["filename"]]
        )

    def test_old_or_missing_outputs_never_published(self):
        report = slider.describe(self.plan())
        req = dict(slider=self.opts, action="train", confirmed=report["signature"])

        def stage(cmd, *args):
            if cmd[5] == "train":
                staging = Path(
                    json.loads(Path(cmd[4]).read_text(encoding="utf-8"))["staging"]
                )
                (staging / report["filename"]).write_bytes(b"stale")
                (staging / "second.safetensors").write_bytes(b"unexpected")

        with patch.object(slider, "backbone_info", return_value=("BF16", 1234)):
            for run in (stage, lambda *args: None):
                with self.assertRaisesRegex(ValueError, "单个"):
                    slider.dispatch(req, self.form, self.dir, run, lambda: None)
        self.assertFalse(Path(report["target"]).exists())

    def test_preview_shows_true_training_order(self):
        job = self.plan()
        self.assertEqual(slider.preview(job), job["rows"][0])
        self.image()
        self.image("positive", color="blue")
        self.image("neutral", color="gray")
        plan = self.plan(mode="pairs")
        out = slider.preview(plan)
        self.assertEqual(set(out["images"]), {"negative", "neutral", "positive"})
        self.assertNotIn("images", slider.describe(plan))
        self.assertEqual(out["caption"], "a teapot")
        self.assertNotEqual(out["images"]["negative"], out["images"]["positive"])

    def test_pair_guardrails(self):
        self.image()
        with self.assertRaisesRegex(ValueError, "positive"):
            self.plan(mode="pairs")
        self.image("positive")
        with self.assertRaisesRegex(ValueError, "完全相同"):
            self.plan(mode="pairs")
        self.image("positive", (32, 48), "blue")
        with self.assertRaisesRegex(ValueError, "宽高比"):
            self.plan(mode="pairs")
        self.image("positive", (96, 64), "blue")
        with self.assertRaisesRegex(ValueError, "共同描述"):
            self.plan(mode="pairs", fallback="")
        self.image("neutral", (48, 32), "gray")
        with self.assertRaisesRegex(ValueError, "中性图"):
            self.plan(mode="pairs", steps=1)
        (self.group / "caption.txt").write_text("一只茶壶", encoding="utf-8-sig")
        job = self.plan(mode="pairs")
        self.assertEqual(job["rows"][0]["caption"], "一只茶壶")
        self.assertEqual(slider.describe(job)["neutral"], 1)
        self.assertTrue(job["vae"])
        self.assertEqual(train.frame_grid(job["rows"][0], 512), (26, 39))
        self.image("other")
        with self.assertRaisesRegex(ValueError, "多余"):
            self.plan(mode="pairs")

    def test_source_isolation(self):
        self.image()
        self.image("positive", color="blue")
        old = slider.describe(self.plan(mode="pairs"))
        self.image("positive", color="navy")
        self.assertNotEqual(
            old["signature"], slider.describe(self.plan(mode="pairs"))["signature"]
        )
        self.form["output"] = str(self.group.parent)
        with self.assertRaisesRegex(ValueError, "分开"):
            self.plan(mode="pairs")

    def test_no_overwrite(self):
        job = self.plan()
        p = Path(job["target"])
        p.mkdir(parents=True)
        (p / "keep.txt").write_text("keep")
        with self.assertRaisesRegex(ValueError, "不会覆盖"):
            self.plan()
        self.assertEqual((p / "keep.txt").read_text(), "keep")

    def test_input_is_rechecked_and_no_partial_exports(self):
        req = dict(slider=self.opts, action="train", confirmed="invalid")

        def run_stage(cmd, *args):
            staging = Path(
                json.loads(Path(cmd[4]).read_text(encoding="utf-8"))["staging"]
            )
            (staging / "partial.txt").write_text("temp")
            raise InterruptedError()

        with patch.object(slider, "backbone_info", return_value=("BF16", 1234)):
            with self.assertRaisesRegex(ValueError, "已变化"):
                slider.dispatch(req, self.form, self.dir, run_stage, lambda: None)
            req["confirmed"] = slider.describe(self.plan())["signature"]
            with self.assertRaises(InterruptedError):
                slider.dispatch(req, self.form, self.dir, run_stage, lambda: None)
        self.assertEqual(list((self.dir / "sliders").iterdir()), [])

    def test_schedule_covers_all(self):
        a = list(train.schedule(7, 25, 9))
        self.assertEqual(a, list(train.schedule(7, 25, 9)))
        for i in range(3):
            self.assertEqual(set(a[7 * i : 7 * (i + 1)]), {(k, i) for k in range(7)})

    def test_source_images_converted_and_unchanged(self):
        self.image()
        path = self.group / "negative.png"
        before = path.read_bytes()
        x = train.pixels(path, (3, 5))
        self.assertEqual(x.shape, (1, 3, 48, 80))
        self.assertTrue(torch.all(x[:, 0] == 1) and torch.all(x[:, 2] == -1))
        self.assertEqual(before, path.read_bytes())


class Targets(unittest.TestCase):
    def test_joint_teacher_shares_noise_and_time_with_images(self):
        data = train.Examples.__new__(train.Examples)
        data.rng = SimpleNamespace(uniform=lambda *args: 0.6)
        data.cache = Path("unused")
        noise = torch.randn(3, 4)
        data.sample = lambda hw: noise
        ends = torch.randn(2, 3, 4)
        pair = dict(negative=ends[0], positive=ends[1], neutral=torch.randn(3, 4))
        tx = dict(caption=torch.ones(1, 4))
        teacher = torch.randn(3, 3, 4)
        with (
            patch.object(torch.Tensor, "cuda", lambda self: self),
            patch.object(train, "load_file", return_value=pair),
            patch.object(data, "teacher", return_value=teacher) as frozen,
        ):
            mode, (image, text) = data.images(0, 0, tx, (1, 3), 0.4, 0.6)
            self.assertEqual(mode, "joint_flow")
            self.assertEqual((text.sigma, image.sigma), (0.6, 0.6))
            torch.testing.assert_close(image.state - 0.6 * image.goals[0].target, ends)
            torch.testing.assert_close(
                image.state + 0.4 * image.goals[0].target, noise.expand_as(ends)
            )
            self.assertIs(image.caption, text.caption)
            expected = ends.mean(dim=0) * 0.4 + noise * 0.6
            torch.testing.assert_close(text.state, expected.expand_as(ends))
            torch.testing.assert_close(frozen.call_args.args[0], expected)
            self.assertEqual(frozen.call_args.args[-1], image.sigma)
            torch.testing.assert_close(
                text.goals[0].target, train.teacher_targets(teacher, 1.0)
            )
            mode, (aligned,) = data.images(0, 3, tx, (1, 3), 0.4, 0.6)
            self.assertEqual(mode, "joint_aligned")
            self.assertEqual([g.name for g in aligned.goals], ["image", "text"])
            self.assertEqual([g.coefficient for g in aligned.goals], [0.6, 0.4])
            self.assertEqual(aligned.strength, 0.5)
            torch.testing.assert_close(
                aligned.state[0], pair["neutral"] * 0.4 + noise * 0.6
            )
            torch.testing.assert_close(aligned.goals[0].target.mean(dim=0), teacher[0])
            torch.testing.assert_close(
                aligned.goals[1].target, train.teacher_targets(teacher, 0.5)
            )

    def test_anchor_trajectory_is_independent_and_uses_both_signs(self):
        data = train.Examples.__new__(train.Examples)
        data.plan = {"size": 256, "trajectory": 4, "anchor_weight": 0.35}
        data.states = {0: torch.ones(2, 2)}
        data.anchor_order = iter([(0, 0), (0, 1), (1, 0)])
        data.anchor_index = [3, 4]
        data.embedding = lambda index: torch.tensor([[index]])
        data.anchor_noise = torch.Generator().manual_seed(8)
        data.serial = False
        randn = torch.randn

        def draw(shape, device, generator):
            return randn(shape, generator=generator)

        def frozen_forward(model, x, captions, hw, sigma):
            self.assertTrue(torch.is_grad_enabled() and x.requires_grad)
            self.assertTrue(x.is_contiguous())
            self.assertEqual(len(x), 1 if data.serial else 2)
            return x * 2

        data.model = object()
        with (
            patch.object(torch.Tensor, "cuda", lambda self: self),
            patch.object(torch, "randn", side_effect=draw),
            patch.object(train, "predict", side_effect=frozen_forward),
        ):
            _, first = data.anchor()
            _, second = data.anchor()
            self.assertEqual(first.sigma, 1.0)
            self.assertEqual(second.sigma, 0.75)
            self.assertEqual(second.strength, 1.0)
            self.assertEqual(first.goals[0].coefficient, 0.35)
            self.assertFalse(first.goals[0].target.requires_grad)
            self.assertFalse(second.state.requires_grad)
            torch.testing.assert_close(first.goals[0].target, first.state * 2)
            torch.testing.assert_close(second.state, first.state * 0.5)
            self.assertTrue(torch.equal(data.states[0], torch.ones(2, 2)))
            data.serial = True
            _, third = data.anchor()
            self.assertEqual(third.caption.item(), 4)
            torch.testing.assert_close(
                third.goals[0].target[0], third.goals[0].target[1]
            )
            self.assertFalse(torch.equal(first.state, third.state))

    def test_each_text_timestep_sees_half_and_full_strength(self):
        for n in range(3, 33):
            for point in range(n):
                passes = [train.text_strength(point + lap * n, n) for lap in range(3)]
                self.assertCountEqual(passes, [1.0, 1.0, 0.5])

    def test_duplicate_text_encoding_fails_before_step(self):
        same = torch.ones((2, 4))
        tx = {"caption": same, "negative": same.clone(), "positive": same * 2}
        with self.assertRaisesRegex(ValueError, "编码后完全相同"):
            train.Examples.text(None, 1, 0, tx, (2, 2))

    def test_teacher_retains_neutral_and_cancels_shared_prompt_change(self):
        t = torch.tensor([[[3.0, 5.0]], [[2.0, 7.0]], [[4.0, 9.0]]])
        expected = torch.tensor([[[2.0, 4.0]], [[4.0, 6.0]]])
        for a in (0.0, 0.5, 1.0):
            targets = train.teacher_targets(t, a)
            torch.testing.assert_close(targets.mean(dim=0), t[0])
            torch.testing.assert_close(targets, t[0] + (expected - t[0]) * a)
            torch.testing.assert_close(
                targets.flip(0), train.teacher_targets(t[[0, 2, 1]], a)
            )
            shared = t.clone()
            shared[1:] += 20
            torch.testing.assert_close(targets, train.teacher_targets(shared, a))

    def test_paired_flow_inverse_and_noise(self):
        z = torch.randn(2, 32, 4)
        noise = torch.randn(32, 4)
        for t in [0.05, 0.4, 0.99]:
            x, v = train.image_targets(z, noise, t)
            torch.testing.assert_close(x - t * v, z)
            torch.testing.assert_close(x + (1 - t) * v, noise.expand_as(z))

    def test_aligned_image_sign_and_strength(self):
        ref = torch.randn(32, 4)
        ends = torch.randn(2, 32, 4)
        x = torch.randn_like(ref)
        base = torch.randn_like(ref)
        for t in (0.35, 0.8, 1.0):
            for strength in (0.5, 1.0):
                multiplier = train.displacement_targets(ends, base, t, strength)
                torch.testing.assert_close(
                    (x - t * multiplier) - (x - t * base),
                    strength * (ends - ends.mean(dim=0)),
                )
        with self.assertRaises(ValueError):
            train.displacement_targets(ends, base, 0.01, 1.0)

    def test_memory_and_projection_sizes(self):
        self.assertEqual(len(slider.projections("light")), 56)
        self.assertEqual(len(slider.projections("balanced")), 84)
        self.assertEqual(len(slider.projections("full")), 252)
        p = {"size": 512, "precision": "BF16", "params": 1000000}
        self.assertTrue(train.memory_choice(p, 7 * 2**30)[1])
        self.assertEqual(train.memory_choice(p, 24 * 2**30), (42, False))


class SignedAxis(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].proj = nn.ModuleDict({"q": nn.Linear(4, 3, bias=False)})
        self.model.requires_grad_(False)
        self.linear = self.model.layers[0].proj["q"]
        self.name = "layers.0.proj.q"
        self.bank = train.ConceptAxis(self.model, [self.name], 2, 55, "cpu")
        self.addCleanup(self.bank.close)
        self.x = torch.randn(6, 4)
        self.frozen = self.linear(self.x).clone()

    def test_exact_signs_zero_and_shared_parameters(self):
        self.bank.enable(slider.SIDES, 3)
        self.assertTrue(torch.equal(self.linear(self.x), self.frozen))
        down, up = self.bank.params()
        self.assertEqual(len(self.bank.params()), 2)
        up.data.fill_(0.25)
        delta = self.x @ (up @ down).T
        for a in (0.0, 0.25, 0.5, 1.0):
            self.bank.enable(slider.SIDES, 3, a)
            both = self.linear(self.x)
            expected = self.frozen + torch.cat((-delta[:3], delta[3:])) * a
            torch.testing.assert_close(both, expected)
            if a == 0:
                self.assertTrue(torch.equal(both, self.frozen))
            for i, side in enumerate(slider.SIDES):
                self.bank.enable([side], 3, a)
                torch.testing.assert_close(
                    both.chunk(2)[i], self.linear(self.x.chunk(2)[i])
                )
        self.bank.enable(slider.SIDES, 7)
        with self.assertRaises(RuntimeError):
            self.linear(self.x)
        for invalid in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                self.bank.enable(slider.SIDES, 3, invalid)
        with self.assertRaises(ValueError):
            self.bank.enable(slider.SIDES[::-1], 3)

    def test_step_signal_guard(self):
        params = self.bank.params()
        opt = torch.optim.AdamW(params)
        with self.assertRaisesRegex(RuntimeError, "投影未参与"):
            train.step_gradients(self.bank, params, opt, True)
        self.bank.enable(slider.SIDES, 3)
        self.linear(self.x).sum().mul(0.0).backward()
        with self.assertRaisesRegex(ValueError, "方向梯度"):
            train.step_gradients(self.bank, params, opt, True)

    def test_fit_signed_axis_interpolates_without_changing_model(self):
        params = self.bank.params()
        x = torch.eye(4)
        inputs = x.repeat(2, 1)
        base = self.linear(x).detach()
        direction = torch.tensor([[0.4, -0.2, 0.6]]).expand(4, -1)
        goal = torch.cat((base - direction, base + direction))
        opt = torch.optim.AdamW(params, lr=0.05, weight_decay=0.0)
        start = self.linear.weight.detach().clone()
        self.bank.enable(slider.SIDES, 4)
        for i in range(160):
            opt.zero_grad(set_to_none=True)
            loss = (self.linear(inputs) - goal).square().mean()
            loss.backward()
            train.step_gradients(self.bank, params, opt, i == 0)
        self.assertLess(loss.item(), 1e-6)
        self.assertTrue(torch.equal(start, self.linear.weight))
        for value in (-1.0, -0.5, 0.0, 0.5, 1.0):
            side = "negative" if value < 0 else "positive"
            self.bank.enable([side], 4, abs(value))
            torch.testing.assert_close(
                self.linear(x), base + direction * value, atol=1e-3, rtol=0.0
            )
        self.bank.disable()
        self.assertTrue(torch.equal(self.linear(self.x), self.frozen))

    def test_serial_and_packed_backward_same_gradients(self):
        def predict(model, x, conditions, hw, t):
            return self.linear(x.flatten(0, 1)).reshape(len(conditions), 3, 3)

        # Nonzero up makes both A and B receive a nonzero gradient.
        self.bank.params()[1].data.normal_(0, 0.2)
        target = torch.randn(2, 3, 3)

        def calc(serial):
            all_params = self.bank.params()
            for p in all_params:
                p.grad = None
            with patch.object(train, "predict", side_effect=predict):
                losses = train.backward(
                    self.model,
                    self.bank,
                    self.x.reshape(2, 3, 4),
                    target,
                    torch.ones(1, 4),
                    (1, 2),
                    0.5,
                    1.0,
                    serial,
                )
            self.assertIsNone(self.bank.scale)
            return torch.tensor(losses), torch.cat(
                [p.grad.flatten() for p in all_params]
            )

        packed = calc(False)
        serial = calc(True)
        for x, y in zip(packed, serial, strict=True):
            torch.testing.assert_close(x, y)

        # Serial/packed equivalence alone would not catch a missing factor of 1/2.
        down, up = self.bank.params()
        down.grad = up.grad = None
        delta = self.x @ down.T @ up.T
        y = self.frozen + torch.cat((-delta[:3], delta[3:]))
        (y.reshape_as(target) - target).square().mean().backward()
        torch.testing.assert_close(
            packed[1], torch.cat([p.grad.flatten() for p in (down, up)])
        )

    def test_checkpoint_recomputation_keeps_the_correct_sign(self):
        from torch.utils.checkpoint import checkpoint

        params = self.bank.params()
        params[1].data.normal_(0, 0.2)
        for sides in (slider.SIDES, slider.SIDES[:1], slider.SIDES[1:]):
            self.bank.enable(sides, 3, 0.5)
            x = self.x[: 3 * len(sides)].clone().requires_grad_(True)
            expected = torch.autograd.grad(self.linear(x).square().mean(), params)
            output = checkpoint(self.linear, x, use_reentrant=False)
            actual = torch.autograd.grad(output.square().mean(), params)
            torch.testing.assert_close(actual, expected)
            self.bank.disable()
            self.assertTrue(torch.equal(self.linear(self.x), self.frozen))

    def test_failed_backward_restores_teacher(self):
        with (
            patch.object(train, "predict", side_effect=RuntimeError("test")),
            self.assertRaisesRegex(RuntimeError, "test"),
        ):
            train.backward(
                self.model,
                self.bank,
                self.x.reshape(2, 3, 4),
                torch.randn(2, 3, 3),
                torch.ones(1, 4),
                (1, 2),
                0.5,
                1.0,
                False,
            )
        self.assertIsNone(self.bank.scale)

    def test_joint_and_anchor_accumulate_one_exact_weighted_gradient(self):
        params = self.bank.params()
        params[1].data.fill_(0.1)

        def predict(model, x, conditions, hw, t):
            return self.linear(x.flatten(0, 1)).reshape(len(conditions), 3, 3)

        caption = torch.ones(1, 4)
        x = self.x.reshape(2, 3, 4)

        def sample(x, goals, amp=1.0):
            return train.Sample(x, caption, (1, 2), 0.6, amp, tuple(goals))

        a = train.Objective("anchor", self.frozen.view(2, 3, 3), 0.25)
        b = train.Objective("text", torch.randn(2, 3, 3), 0.75 * 0.4)
        c = train.Objective("image", torch.randn(2, 3, 3), 0.75 * 0.6)
        anchor = sample(x, [a])
        for aligned in (True, False):
            samples = (
                [sample(x, [b, c], 0.5)]
                if aligned
                else [sample(x, [c]), sample(x.flip(0), [b])]
            )
            data = SimpleNamespace(
                next=lambda i, v: ("joint", samples),
                anchor_index=[0],
                anchor=lambda: (0, anchor),
            )
            for serial in (False, True):
                for p in params:
                    p.grad = None
                with patch.object(train, "predict", side_effect=predict):
                    metrics = train.accumulate(
                        self.model, self.bank, data, 0, 0, serial
                    )
                self.assertIsNone(self.bank.scale)
                # A direct dense computation, independent of the hook/packing implementation.
                down, up = params
                reference = 0.0
                for ex in [*samples, anchor]:
                    p = torch.stack(
                        [
                            part
                            @ (self.linear.weight + scale * ex.strength * (up @ down)).T
                            for scale, part in zip((-1, 1), ex.state, strict=True)
                        ]
                    )
                    for goal in ex.goals:
                        mse = (p - goal.target).square().mean()
                        self.assertAlmostEqual(
                            mse.item(), metrics["loss_" + goal.name], places=5
                        )
                        reference = reference + goal.coefficient * mse
                self.assertAlmostEqual(metrics["loss"], reference.item(), places=5)
                self.assertGreater(metrics["loss_anchor"], 0)
                torch.testing.assert_close(
                    tuple(p.grad for p in params),
                    torch.autograd.grad(reference, params),
                )

    def test_no_export_zero_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            plan = dict(
                staging=td,
                name="test",
                steps=2,
                rank=2,
                mode="pairs",
                model="private/data/base.safetensors",
                labels={"negative": "厚涂", "positive": "水彩"},
                rows=[dict(caption="private prompt")],
            )
            with self.assertRaisesRegex(ValueError, "全为零"):
                train.export(plan, self.bank)
            self.bank.params()[1].data.fill_(0.125)
            train.export(plan, self.bank)
            path = Path(td) / "test.safetensors"
            self.assertEqual(list(Path(td).iterdir()), [path])
            with safe_open(path, framework="pt") as file:
                meta = file.metadata()
                self.assertEqual(meta["ss_network_module"], "networks.lora")
                self.assertEqual(meta["km_negative"], "厚涂")
                self.assertEqual(meta["km_positive"], "水彩")
                self.assertNotIn("private", json.dumps(meta))
            data = load_file(path)
            prefix = "diffusion_model." + self.name + "."
            self.assertEqual(
                set(data),
                {prefix + k for k in ("lora_down.weight", "lora_up.weight", "alpha")},
            )
            down = data[prefix + "lora_down.weight"]
            up = data[prefix + "lora_up.weight"]
            self.assertEqual(down.dtype, torch.bfloat16)
            self.assertEqual(up.dtype, torch.bfloat16)
            ratio = data[prefix + "alpha"].item() / down.shape[0]
            self.assertEqual(ratio, 1.0)
            for value in (-1, -0.5, 0, 0.5, 1):
                actual = (
                    self.x
                    @ (self.linear.weight + value * ratio * up.float() @ down.float()).T
                )
                side = "negative" if value < 0 else "positive"
                self.bank.enable([side], len(self.x), abs(value))
                torch.testing.assert_close(
                    self.linear(self.x), actual, atol=1e-3, rtol=0.0
                )

    def test_no_export_nonfinite(self):
        self.bank.params()[0].data.fill_(float("nan"))
        with self.assertRaises(ValueError):
            self.bank.tensors()


if __name__ == "__main__":
    unittest.main()
