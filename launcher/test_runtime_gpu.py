"""CUDA regression checks for the optional job-local training optimisations."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
    "requires CUDA sm80+",
)
class RuntimeGPU(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator(device="cuda").manual_seed(302)

    def test_local_tuning_choices(self):
        import forward_mm as fm

        shape = (3072, 3072)
        blas = {"impl": "cublas"}
        table = {
            "m1024_n3072_k3072_torch.bfloat16_bFalse": dict(impl="retired"),
            "m2048_n3072_k3072_torch.bfloat16_bFalse": blas,
            "m4096_n3072_k3072_torch.bfloat16_bFalse": fm.FUSED,
            "m8192_n3072_k3072_torch.bfloat16_bFalse": fm.FUSED,
        }
        backend = SimpleNamespace(
            tuner=SimpleNamespace(table=lambda *args: table),
            fused_candidates=lambda *args: [blas, fm.FUSED],
            pow2=lambda x, y: 1 << (max(x, y) - 1).bit_length(),
        )

        def candidates(limit):
            return list(fm.references(backend, shape, "cuda:0", limit))

        self.assertEqual(candidates(1000), [])
        self.assertEqual(candidates(1024), [])
        self.assertEqual(candidates(1025), [(blas, [2048], 1025)])
        self.assertEqual(
            candidates(6000), [(blas, [2048], 1033), (fm.FUSED, [4096, 8192], 4105)]
        )
        self.assertEqual(len(table), 4)

    def test_int8_tail_and_dispatch(self):
        import forward_mm as fm

        from kohakumoss_kernels.backends.triton import int8

        def rand(*shape):
            return torch.randint(
                -127, 128, shape, device="cuda", generator=self.gen, dtype=torch.int8
            )

        for (n, k), cfg in fm.SHAPES.items():
            with self.subTest(n=n, k=k), torch.cuda.stream(torch.cuda.Stream()):
                x, w = rand(1025, k), rand(n, k)
                x[0].zero_()
                x[-1].fill_(-127)
                w[0].fill_(127)
                rs = torch.rand(len(x), device="cuda", generator=self.gen)
                cs = torch.rand(n, device="cuda", generator=self.gen)
                args = x, rs, w, cs, None, torch.bfloat16
                self.assertTrue(fm.eligible(*args))
                self.assertFalse(fm.eligible(x.T.contiguous().T, *args[1:]))
                self.assertFalse(fm.eligible(x[:-2], rs[:-2], *args[2:]))
                self.assertFalse(fm.eligible(*args[:4], cs, args[-1]))
                self.assertFalse(fm.eligible(*args[:5], torch.float16))
                ref = int8.gemm_runner(cfg)(*args)
                self.assertTrue(torch.equal(ref, fm.product(*args[:4], fm.TILE)))
                report = dict(checks=[], hits=0, fallback=0)
                with (
                    patch.dict(int8._RESOLVED),
                    patch.object(int8, "gemm_runner", int8.gemm_runner),
                    patch.object(
                        fm,
                        "references",
                        side_effect=lambda b, s, d, m: [(fm.SHAPES[s], [2048], 1025)],
                    ),
                    patch.object(
                        fm, "probe", side_effect=lambda *a: dict(enabled=True, hits=0)
                    ),
                ):
                    fm.install(report)
                    fn = int8.gemm_runner(cfg)
                    key = (
                        "fwd",
                        x.device.index,
                        int8.pow2(len(x), 32),
                        n,
                        k,
                        torch.bfloat16,
                        True,
                    )
                    int8._RESOLVED.pop(key, None)
                    self.assertTrue(torch.equal(ref, fn(*args)))
                    int8._RESOLVED[key] = fn
                    self.assertTrue(torch.equal(ref, fn(*args)))
                    # A different settled implementation has not been timed.
                    other = int8.gemm_runner(
                        fm.FUSED if cfg["impl"] == "cublas" else {"impl": "cublas"}
                    )
                    int8._RESOLVED[key] = other
                    self.assertTrue(torch.equal(ref, other(*args)))
                    self.assertEqual((report["hits"], report["fallback"]), (1, 2))

    def test_clipped_adamw(self):
        import fused_update as fu

        from kohakumoss.training.optim.bundle.base import make_clipper

        def create(params):
            opt = torch.optim.AdamW(
                params, fused=True, betas=(0.9, 0.95), lr=1.0e-4, weight_decay=0.01
            )
            return SimpleNamespace(optimizer=opt, clip=make_clipper(1.0))

        xs = [
            torch.randn(n, device="cuda", generator=self.gen)
            for n in (1024, 4096, 8192)
        ]
        ys = [x.clone() for x in xs]
        a, b = create(xs), create(ys)
        r = dict(hits=0, fallback=0)
        fu.connect(b, 1.0, r)
        for i, norm in enumerate((0.05, 8.0, 3.0, 0.1, 2.0, 0.4, 1.0)):
            for j, (x, y) in enumerate(zip(xs, ys)):
                if i == 3 and j == 0:
                    x.grad = y.grad = None
                else:
                    x.grad = torch.randn(x.shape, device="cuda", generator=self.gen)
                    y.grad = x.grad.clone()
            for obj, ps in [(a, xs), (b, ys)]:
                if i == 2:
                    obj.optimizer.param_groups[0]["lr"] = 4.0e-5
                if i == 6:
                    # Replacing a state tensor invalidates the cached pointer table.
                    state = obj.optimizer.state[ps[1]]
                    state["exp_avg"] = state["exp_avg"].clone()
                grads = [p.grad for p in ps if p.grad is not None]
                obj.clip(grads, torch.tensor(norm, device="cuda"))
                obj.optimizer.step()
            for x, y in zip(xs, ys):
                self.assertTrue(torch.equal(x, y))
                if x.grad is not None:
                    self.assertTrue(torch.equal(x.grad, y.grad))
                for key in fu.STATE_KEYS:
                    self.assertTrue(
                        torch.equal(
                            a.optimizer.state[x][key], b.optimizer.state[y][key]
                        )
                    )
        self.assertEqual((r["hits"], r["fallback"]), (4, 3))
        plan = fu.Plan(b.optimizer)
        b.optimizer.state[ys[0]]["exp_avg_sq"].resize_(1)
        self.assertFalse(plan.ready([y.grad for y in ys]))
        self.assertFalse(fu.compatible(torch.optim.AdamW(xs, fused=False)))

    def test_attention_checkpoint(self):
        import attention_reuse
        import backward_engine

        from kohakumoss_kernels.backends.triton.attention import varlen as va

        r = {}
        cache = attention_reuse.Reuse(r)
        cfg = dict(BM=128, BN=32, warps=4, stages=2)
        run = cache.bind(partial(va._run_fwd, cfg))
        n, h = 1170, 24
        q, k, v, dy = [
            torch.randn(
                n, h, 128, device="cuda", generator=self.gen, dtype=torch.bfloat16
            )
            for _ in range(4)
        ]
        cu = torch.tensor([0, 145, n], device="cuda", dtype=torch.int32)
        inp = q, k, v, cu, 1025, 128**-0.5

        def buffers():
            return (
                torch.empty_like(q),
                torch.empty(h, n, device="cuda"),
                torch.empty(h, n, device="cuda"),
            )

        def derivatives(parts):
            y, m, lg = parts
            args = q, k, v, dy, m, lg, torch.empty_like(m), cu, 1025, inp[-1], y
            result = [torch.empty_like(q) for _ in range(3)]
            va._run_fused(backward_engine.FUSED_CONFIG, args, *result)
            return result

        orig = buffers()
        again = buffers()
        with cache.training(32 << 20):
            fwd, replay = cache.contexts()
            with fwd:
                run(*inp, *orig)
            with replay:
                run(*inp, *again)
            self.assertEqual(cache.live, 0)
            self.assertEqual(r["hits"], 1)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(orig, again)))
            for a, b in zip(derivatives(orig), derivatives(again)):
                torch.testing.assert_close(a, b, rtol=0.001, atol=0.002)
            # Sequence mutation forces native recomputation.
            fwd, replay = cache.contexts()
            with fwd:
                run(*inp, *orig)
            cu.add_(0)
            with replay:
                run(*inp, *again)
            self.assertEqual(r["misses"], 1)
            self.assertEqual(cache.live, 0)
        for budget in (0, 128):
            with cache.training(budget):
                fwd, replay = cache.contexts()
                with fwd:
                    run(*inp, *orig)
                with replay:
                    run(*inp, *again)
                self.assertEqual(r["hits"], 1)
        with self.assertRaisesRegex(ValueError, "test abort"), cache.training(32 << 20):
            with cache.contexts()[0]:
                run(*inp, *orig)
                raise ValueError("test abort")
        self.assertFalse(cache.active)
        self.assertFalse(cache.frames)
        self.assertEqual(cache.live, 0)

    def test_streamed_ring_and_sampling(self):
        import live_memory

        from kohakumoss.offload.weights import stream
        from kohakumoss.offload.weights.streaming.copier import H2DCopier
        from kohakumoss.offload.weights.streaming.device import DeviceStreams
        from kohakumoss.offload.weights.streaming.timing import SpanTimer
        from kohakumoss.training.callbacks.evaluate import SampleGrid

        dev = DeviceStreams(torch.device("cuda:0"), torch.cuda, True)
        host = [
            {"proj.a": torch.full((8, 128), i, dtype=torch.int8, pin_memory=True)}
            for i in range(7)
        ]
        stats = dict(bytes_h2d=0, host_syncs=0, loads=0)
        copier = H2DCopier(dev, 3, len(host), True, False, stats, SpanTimer(dev, stats))
        ctrl = live_memory.Controller(dict(reserve_mib=512, dynamic=True), {})
        with (
            patch.object(stream, "SlotRing", stream.SlotRing),
            patch.object(SampleGrid, "on_step_end", lambda *args: ctrl.ring.n_slots),
        ):
            ctrl.install()
            ring = stream.SlotRing(
                host,
                {"proj.a": ((8, 128), torch.int8)},
                dev.device,
                3,
                1,
                copier,
                stats,
            )
            self.assertIs(ring, ctrl.ring)
            seen = []
            for slots in (3, 6, 7, 2, 5):
                live_memory.resize(ring, slots)
                for i in range(len(host)):
                    ring.ensure(i)
                    ring.prefetch(i + 1)
                    seen.append(ring.slot(i, "proj.a").clone())
                    ring.release(i)
            self.assertEqual(
                SampleGrid.on_step_end(None, SimpleNamespace(step=10), None), 3
            )
            self.assertEqual(len(copier.free), 3)
            self.assertEqual(len(copier.ready), 3)
            self.assertGreater(stats["bytes_h2d"], 0)
            for i, x in enumerate(seen):
                self.assertTrue(torch.equal(x.cpu(), host[i % len(host)]["proj.a"]))


if __name__ == "__main__":
    unittest.main()
