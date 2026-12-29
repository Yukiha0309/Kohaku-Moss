"""Model-free coverage for the seven optional training features."""

import itertools
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import adaptive
import core
import engine_plus
import layer_plan
import live_memory
import mixed_precision as mixed
import torch
from precision_stream import cutoff, refresh_exclusions, repack, slot_sizes
from quant_residual import Compensation, fit_rows
from selective_blocks import choose
from transfer_budget import TransferBudget

MIB = 1 << 20


def dataset(n=4):
    rows = [
        dict(
            index=i,
            part=p,
            elements=((j % 3) + 1) * MIB,
            tokens=64,
            output=1 + (i + j) % 3,
            gradient=2 + j / 2,
            grad16=1 + j / 3,
        )
        for i in range(n)
        for j, p in enumerate(adaptive.PARTS)
    ]
    return dict(key="test", mode="int8", steps=2, depth=n, pool=16, rows=rows)


class ProjectionPolicy(unittest.TestCase):
    def test_optimal_allocation_and_no_double_counting(self):
        data = dataset(2)
        for slots, budget in [(2, 5), (2, 8), (2, 17)]:
            a = mixed.choose_v2(data, budget, slots)
            rows = a["rows"]
            best = 0
            for sel in itertools.product((0, 1), repeat=len(rows)):
                score = sum(x * row["risk"] for x, row in zip(sel, rows))
                cost = sum(x * row["elements"] for x, row in zip(sel, rows))
                if cost <= budget * MIB:
                    best = max(score, best)
            self.assertFalse(set(a["selected"]) & set(a["grad16"]))
            self.assertLessEqual(a["extra"], budget)
            selected = [
                r
                for r in rows
                if f"layers.{r['index']}.proj.{r['part']}" in a["selected"]
            ]
            self.assertAlmostEqual(best, sum(r["risk"] for r in selected))
            self.assertEqual(sum(r["elements"] / MIB for r in selected), a["extra"])

    def test_streamed_envelope_and_stability(self):
        data = dataset(7)
        rng = random.Random(723)
        for count in range(2, 8):
            result = mixed.choose_v2(data, 19, count)
            assigned = set(result["selected"])
            usage = [0] * 7
            for row in data["rows"]:
                if f"layers.{row['index']}.proj.{row['part']}" in assigned:
                    usage[row["index"]] += row["elements"]
            self.assertEqual(sum(slot_sizes(usage, count)), result["extra"] * MIB)
            self.assertLessEqual(result["extra"], 19)
            rng.shuffle(data["rows"])
            self.assertEqual(result["mask"], mixed.choose_v2(data, 19, count)["mask"])
        data["rows"][0]["grad16"] = float("nan")
        with self.assertRaises(ValueError):
            mixed.choose_v2(data, 19, 3)

    def test_model_identity_and_signature(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.safetensors"
            weights = {
                f"layers.0.proj.{k}.weight": torch.ones(3, 2, dtype=torch.bfloat16)
                for k in ("qkv", "o", "ffn_up_gate", "ffn_down")
            }
            save_file(weights, path)
            source = mixed.original_model(path)
            self.assertEqual(mixed.verify_model(source), path)
            v = core.defaults(dict(protect="adaptive2", int8_compute="on"))
            info = dict(workload="a", images=16)
            keys = [
                adaptive.signature(dict(v, **opts), path, info)
                for opts in (
                    {},
                    dict(residual="mse"),
                    dict(protect="adaptive"),
                    dict(int8_compute="off"),
                    dict(refine="tail"),
                )
            ]
            self.assertEqual(len(set(keys)), len(keys))
            weights["layers.0.proj.qkv.weight"] = torch.ones(8, 3)
            save_file(weights, path)
            for fn, obj in ((mixed.verify_model, source), (mixed.original_model, path)):
                with self.assertRaises(ValueError):
                    fn(obj)

    def test_joint_protection_includes_every_smaller_ring(self):
        data = dataset(8)
        for row in data["rows"]:
            row.update(elements=6 * MIB, output=0, gradient=0, grad16=0)
            if row["index"] == 0 and row["part"] == "q":
                row["output"] = 100.0
            if row["index"] == 6 and row["part"] == "v":
                row.update(elements=4 * MIB, output=1.0)
        for n in (2, 3, 5, 7, 8):
            allocation = mixed.choose_v2(data, 8, n, joint=True)
            self.assertEqual(allocation["selected"], ["layers.6.proj.v"])
            self.assertEqual(allocation["extra"], 4 if n == 8 else 8)
        self.assertIn("layers.0.proj.q", mixed.choose_v2(data, 8, 5)["selected"])
        for n in range(2, 9):
            for budget in (4, 13, 59, 95):
                a = mixed.choose_v2(dataset(8), budget, n, joint=True)
                usage = [0] * 8
                for r in a["rows"]:
                    if f"layers.{r['index']}.proj.{r['part']}" in a["selected"]:
                        usage[r["index"]] += r["elements"]
                for k in range(2, n + 1):
                    self.assertLessEqual(sum(slot_sizes(usage, k)), budget * MIB)

    def test_joint_growth_protects_future_shrink(self):
        ctrl = live_memory.Controller(
            dict(joint=True, reserve_mib=512, max_tokens=1024, dynamic=True), {}
        )
        ctrl.observations = 10
        ctrl.mixed_budget = 12
        ring = SimpleNamespace(
            n_slots=2,
            n=6,
            protected_bytes=[0, 4 * MIB, 5 * MIB, 0, 0, 0],
            block_bytes=[108 * MIB] * 6,
        )
        # n=4 is too large even though both n=3 and n=6 would fit.
        self.assertEqual(ctrl.allocate(ring, 6000, 0, 400, 500, 12)[0], 3)

    def test_joint_choices_match_exhaustive_search(self):
        data = dataset(5)
        options = []
        for row in data["rows"]:
            row.update(gradient=0, grad16=0)
            if row["part"] in ("q", "v"):
                options.append(row)
            else:
                row.update(output=0, elements=32 * MIB)
        for count in (2, 4, 5):
            scores = {}
            for mask in itertools.product((False, True), repeat=len(options)):
                used = [0] * 5
                score = 0
                for bit, row in zip(mask, options):
                    if bit:
                        used[row["index"]] += row["elements"]
                        score += row["output"] ** 2
                need = max(sum(slot_sizes(used, k)) for k in range(2, count + 1))
                scores[need] = max(score, scores.get(need, 0))
            for budget in (3, 8, 11, 16):
                plan = mixed.choose_v2(data, budget, count, joint=True)
                best = max(score for n, score in scores.items() if n <= budget * MIB)
                gain = sum(
                    row["risk"]
                    for row in plan["rows"]
                    if f"layers.{row['index']}.proj.{row['part']}" in plan["selected"]
                )
                self.assertEqual(gain, best)

    def test_disabled_by_default_and_validated(self):
        import bridge

        with tempfile.TemporaryDirectory() as td:
            v = core.defaults(
                dict(
                    weights=td,
                    dataset=td,
                    output=td,
                    cache="offline",
                    stream_override="ring",
                    base_precision="int8",
                    transformer="base_bf16.safetensors",
                    precision="bf16",
                    algorithm="lora",
                    batching="tokens",
                )
            )
            self.assertFalse(engine_plus.enabled(v))
            (Path(td) / "diffusion_models").mkdir()
            (Path(td) / "diffusion_models" / v["transformer"]).touch()
            v.update(engine_plus.ADVANCED, protect="adaptive2", slot_plan="joint")
            adaptive.validate(v)
            cfg, _ = core.config(v)
            opts = engine_plus.options(v, cfg)
            self.assertTrue(
                all(
                    opts[k]
                    for k in (
                        "mixed2",
                        "compensate",
                        "dynamic",
                        "joint",
                        "lora_kernel",
                        "mlp_kernel",
                        "retain_mib",
                    )
                )
            )
            self.assertEqual(opts["tail_pct"], 20)
            self.assertEqual(
                bridge.short_config(v, dict(cfg, CACHE_DIR=td), td, "smoke", 8)[
                    "SAVE_FORMAT"
                ],
                "none",
            )
            self.assertFalse(cfg["INT8_COMPUTE"])  # weight-only is supported
            for invalid in (
                dict(residual="force"),
                dict(refine_pct="0"),
                dict(refine_pct="100"),
                dict(protect="adaptive"),
                dict(algorithm="full"),
                dict(algorithm="dora"),
                dict(precision="fp16"),
                dict(base_precision="compute"),
                dict(cache="online"),
                dict(retain_mib="5"),
                dict(mlp_kernel="auto"),
                dict(lora_kernel="force"),
                dict(slot_plan="dynamic"),
                dict(train_text_refiner="True"),
                dict(checkpoint_plan="unknown"),
                dict(transformer=""),
            ):
                with self.subTest(**invalid), self.assertRaises(ValueError):
                    core.config(dict(v, **invalid))
            with self.assertRaises(ValueError):
                core.trials(v, True)
            with patch.object(layer_plan, "slots", return_value={"n": 38}):
                form, _ = layer_plan.auto(dict(v, stream_resident="24"))
                self.assertEqual(form["stream_resident"], "24")


class Residual(unittest.TestCase):
    def test_reconstruction(self):
        from kohakumoss.quant.weights import quantize

        rnd = torch.Generator().manual_seed(2600)
        w = torch.randn(96, 319, generator=rnd).bfloat16()
        w[0].zero_()
        w[1].fill_(0.25)
        w[2, 0] = 1000
        saved = w.clone()
        q, s = quantize(w, "int8")
        qq, ss, stats = fit_rows(w, q, s)
        self.assertTrue(torch.equal(w, saved))
        self.assertTrue(torch.isfinite(ss).all() and (ss > 0).all())
        self.assertEqual(qq.dtype, torch.int8)
        self.assertGreater(stats[0].item(), stats[1].item())
        for dtype in (torch.bfloat16, torch.float32):
            old = (q * s[:, None]).to(dtype).float()
            new = (qq * ss[:, None]).to(dtype).float()
            self.assertTrue(
                (
                    (w.float() - new).square().sum(1)
                    <= (w.float() - old).square().sum(1)
                ).all()
            )
        report = {}
        comp = Compensation(report)
        comp.fit(w, q, s)
        comp.finish()
        self.assertEqual(report["rows"], len(w))
        self.assertGreater(report["weightErrorReductionPct"], 0)


class Scheduling(unittest.TestCase):
    def test_aggregate_timing_keeps_transition_step(self):
        rows = [
            dict(
                step=i, step_time=t, tokens_per_s=1000 / t, samples_per_s=2 / t, loss=1
            )
            for i, t in enumerate((120, 1, 2, 3, 10), 1)
        ]
        sample = core.measured(rows, 5)
        self.assertEqual(sample["step_time"], 2.5)
        self.assertEqual(sample["totalSec"], 16)
        self.assertEqual(sample["totalTokens"], 4000)
        self.assertEqual(sample["overallTokensPerSec"], 250)
        self.assertEqual(sample["totalSamples"], 8)
        self.assertEqual(sample["stepP95"], 10)
        for bad in [
            rows[1:],
            [dict(rows[0], skipped_steps=1), *rows[1:]],
            [*rows[:-1], dict(rows[-1], tokens_per_s=float("inf"))],
        ]:
            with self.assertRaises(ValueError):
                core.measured(bad, 5)

    def test_checkpoint_regions_match_backward(self):
        from selective_blocks import Selective
        from torch import nn

        from kohakumoss.memory.runners import CheckpointRunner
        from kohakumoss.model.block import JointBlock

        class Block(JointBlock):
            def __init__(self):
                nn.Module.__init__(self)
                self.proj = {
                    "ffn_up_gate": SimpleNamespace(in_features=8, out_features=32)
                }
                self.factor = nn.Parameter(torch.tensor(0.6))

            def attn_part(self, x, ctx):
                return x + torch.tanh(x * self.factor)

            def ffn_part(self, y, ctx):
                return y + 0.25 * torch.sin(y * self.factor)

            def forward(self, x, ctx):
                return self.ffn_part(self.attn_part(x, ctx), ctx)

        blocks = [Block() for _ in range(5)]
        leaf = torch.linspace(-1, 1, 32).view(4, 8).requires_grad_()

        def train(runner):
            x = leaf
            for i, block in enumerate(blocks):
                x = runner.run(i, block, x, None)
            return x, *torch.autograd.grad(
                x.square().sum(), [leaf] + [b.factor for b in blocks]
            )

        ref = train(CheckpointRunner().bind(blocks))
        previous = CheckpointRunner._resolve
        report = {}
        cp = Selective(report)
        try:
            cp.install()
            runner = CheckpointRunner().bind(blocks)
            with cp.training(14):
                actual = train(runner)
            self.assertEqual(
                (report["whole"], report["attention"], report["checkpointed"]),
                (1, 1, 3),
            )
            self.assertEqual(cp.cap, 0)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(ref, actual)))
        finally:
            CheckpointRunner._resolve = previous

    def test_partial_budget(self):
        self.assertEqual(choose(42, 6144, 3072, 8192, 2, 0), (0, False, 0))
        for tokens in (1, 513, 3072, 6144):
            previous = 0
            for mb in range(16, 1537, 11):
                full, half, total = choose(42, tokens, 3072, 8192, 2, mb * MIB)
                self.assertLessEqual(full + int(half), 42)
                self.assertLessEqual(total, mb * MIB)
                self.assertGreaterEqual(2 * full + int(half), previous)
                previous = 2 * full + int(half)

    def test_transition_is_step_based(self):
        for steps, percent, expect in (
            (2, 1, 1),
            (2, 99, 1),
            (4, 20, 3),
            (27, 20, 21),
            (3000, 20, 2400),
        ):
            self.assertEqual(cutoff(steps, percent), expect)
        for steps, pct in ((1, 50), (4, 0), (2, 100)):
            with self.assertRaises(ValueError):
                cutoff(steps, pct)

    def test_feedback_and_limits(self):
        row = {}
        policy = TransferBudget(row)
        self.assertEqual(policy.quota(100, 50), (100, 50))
        policy.observe(300, 100, 1_000_000_000)
        self.assertEqual(policy.quota(100, 50), (50, 25))
        policy.reset()
        self.assertEqual(policy.quota(100, 50), (100, 50))
        ctrl = live_memory.Controller(
            dict(
                joint=True,
                reserve_mib=1024,
                max_tokens=6000,
                reuse_mib=512,
                retain_mib=768,
                dynamic=True,
            ),
            {},
        )
        ctrl.per = 128
        r = SimpleNamespace(n_slots=20, n=42)
        self.assertEqual(ctrl.allocate(r, 8000, 0, 1200, 2800, 1), (20, 1280))
        ctrl.observed_tokens, ctrl.observations = 6000, 4
        self.assertEqual(ctrl.allocate(r, 8000, 0, 1200, 2800, 4), (24, 1280))
        self.assertLess(ctrl.allocate(r, 1600, 200, 2600, 2900, 7)[0], 20)
        for free in range(0, 8000, 42):
            target, cache = ctrl.allocate(r, free, 0, 2600, 2800, 12)
            self.assertLessEqual(
                cache + max(0, target - 20) * 128, max(free - 1024 - 2600, 0)
            )
            self.assertTrue(2 <= target <= r.n)

    def test_mixed_resize_and_prefetch(self):
        from kohakumoss.offload.weights.streaming.ring import SlotRing

        class Copier:
            trainable = False
            waited = None

            def copy(self, src, dst, slot, index):
                for key in src:
                    dst[key].copy_(src[key])

            def wait(self, slot):
                self.waited = slot

            def mark_free(self, slot):
                pass

        host = [
            {"proj.q": torch.full((i + 1, 27), i, dtype=torch.bfloat16)}
            if i % 2
            else {
                "proj.k:q": torch.full((2, 160), i, dtype=torch.int8),
                "proj.k:scale": torch.full((2,), i / 8),
            }
            for i in range(9)
        ]
        ring = adaptive.packed_ring(SlotRing)(
            host, {}, "cpu", 6, 4, Copier(), {"loads": 0}
        )
        # Activation offload must stop excluding recycled device pointers
        # after each resize. Keep any unrelated exclusions intact.
        ring._km_offload = SimpleNamespace(skip={-1})
        ring._km_ptrs = set()
        refresh_exclusions(ring)
        for n in (2, 6, 9, 7, 5, 8, 3, 9):
            repack(ring, n)
            self.assertEqual(
                ring._km_offload.skip,
                {-1, *(buf.untyped_storage().data_ptr() for buf in ring.buffers)},
            )
            self.assertEqual(
                [t.nbytes for t in ring.buffers], slot_sizes(ring.block_bytes, n)
            )
            order = [7, 3, 4, 2, 1, 0, 5, 8] + list(range(9)) + list(reversed(range(9)))
            for i, j in zip(order, order[1:]):
                ring.ensure(i)
                self.assertEqual(ring.copier.waited, ring.slot_of[i])
                ring.prefetch(j)
                for name in host[i]:
                    self.assertTrue(torch.equal(ring.slot(i, name), host[i][name]))
                ring.release(i)
        repack(ring, 2)
        old = list(ring.buffers)
        with patch.object(torch, "empty", side_effect=torch.cuda.OutOfMemoryError()):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                repack(ring, 7)
        self.assertEqual(ring.n_slots, 2)
        self.assertEqual([id(x) for x in old], [id(x) for x in ring.buffers])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class FusedKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.get_device_capability()[0] < 8:
            raise unittest.SkipTest("SM80 or later")

    def test_compensation_matches_original_bound(self):
        import residual_cuda

        from kohakumoss.quant.weights import quantize

        g = torch.Generator(device="cuda").manual_seed(2481)
        for k in (325, 3072, 8192):
            w = torch.randn(257, k, dtype=torch.bfloat16, device="cuda", generator=g)
            w[0].zero_()
            w[1].fill_(1)
            q, s = quantize(w, "int8")
            qq, ss, report = residual_cuda.fit(w, q, s)
            self.assertLess(report[1], report[0])
            self.assertTrue((ss > 0).all())
            for dtype in (torch.float32, torch.bfloat16):
                before = (q * s[:, None]).to(dtype).float()
                after = (qq * ss[:, None]).to(dtype).float()
                self.assertTrue(
                    (
                        (w.float() - after).square().sum(1)
                        <= (w.float() - before).square().sum(1)
                    ).all()
                )

    def test_epilogues_odd_rows_and_gradients(self):
        import adapter_cuda

        from kohakumoss_kernels.backends.triton.blocks.ffn import situ_glu
        from kohakumoss_kernels.tuning import tuner

        tuner.set_mode("off")
        gen = torch.Generator(device="cuda").manual_seed(65)

        def rand(a, b):
            return (
                torch.randn(a, b, device="cuda", dtype=torch.bfloat16, generator=gen)
                .mul_(0.0625)
                .requires_grad_()
            )

        for rows, k, n, r, gain in (
            (115, 256, 640, 32, 1.0),
            (301, 128, 512, 24, 0.5),
            (1027, 3072, 3072, 32, 1.0),
        ):
            x, d, u, b = rand(rows, k), rand(r, k), rand(n, r), rand(rows, n)
            args = x, d, u, b
            for mlp in (False, True):
                grad = rand(rows, n // 2 if mlp else n).detach()
                native = b + ((x @ d.T) @ u.T) * gain
                if mlp:
                    native = situ_glu(native)
                test = adapter_cuda.apply(
                    *args, gain, mlp, (32, 64, 4, False, False, False)
                )
                self.assertTrue(torch.equal(test, native))
                expected = torch.autograd.grad(native, args, grad)
                got = torch.autograd.grad(test, args, grad)
                for a, c in zip(expected, got):
                    self.assertTrue(torch.equal(a, c))


if __name__ == "__main__":
    unittest.main()
