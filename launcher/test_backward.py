"""Optional GPU regression tests. Run .venv/Scripts/python.exe -B launcher/test_backward.py."""

import itertools
import unittest
from functools import partial
from unittest.mock import Mock, patch

import backward_engine as engine
import torch


def dense_gradients(q, k, v, dy, parts, scale):
    """Independent, per-image FP32 softmax autograd oracle."""
    grads = []
    for block in zip(*(x.split(parts) for x in (q, k, v, dy))):
        a, b, c = [x.float().transpose(0, 1).requires_grad_() for x in block[:3]]
        prob = ((a @ b.transpose(-1, -2)) * scale).softmax(-1)
        g = torch.autograd.grad(prob @ c, (a, b, c), block[3].float().transpose(0, 1))
        grads.append([x.transpose(0, 1) for x in g])
    return [torch.cat(xs) for xs in zip(*grads)]


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
    "CUDA sm80+",
)
class Backward(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator(device="cuda").manual_seed(1651)

    def test_int8(self):
        import backward_mm as mm

        from kohakumoss_kernels.backends.triton import int8
        from kohakumoss_kernels.int8 import op

        def quant(shape):
            return torch.randint(
                -127, 128, shape, device="cuda", generator=self.gen, dtype=torch.int8
            )

        for (k, n), cfg in mm.CONFIGS.items():
            with self.subTest(k=k, n=n), torch.cuda.stream(torch.cuda.Stream()):
                g, w = quant((1025, k)), quant((k, n))
                g[0].zero_()
                g[-1].fill_(-127)
                w[:, 0].fill_(127)
                s = torch.rand(len(g), generator=self.gen, device="cuda")
                ref = int8.epilogue(
                    int8.int_mm(g, int8.col_major(w)), s, None, None, 0, torch.bfloat16
                )
                self.assertTrue(torch.equal(mm.product(g, w, s, cfg), ref))
                dy = g.bfloat16()
                scale = torch.ones(k, device="cuda")
                self.assertTrue(mm.eligible(dy, w, scale, 0, "int8"))
                self.assertFalse(mm.eligible(dy, w, scale, 32, "int8"))
                self.assertFalse(mm.eligible(dy, w, scale, 0, "16bit"))
                self.assertFalse(mm.eligible(dy[:99], w, scale, 0, "int8"))
                self.assertFalse(mm.eligible(dy.T.contiguous().T, w, scale, 0, "int8"))
                report = dict(checks=[], hits=0, fallback=0)
                with (
                    patch.dict(op._LAUNCHERS),
                    patch.object(
                        engine, "probe_mm", side_effect=lambda *a: dict(enabled=True)
                    ),
                ):
                    engine.install_mm(report)
                    for grad in (dy, dy[:99]):
                        ref = int8.dgrad(grad, w, scale, 0, "int8")
                        got = op.input_grad(grad, w, scale, 0, "int8", "triton")
                        self.assertTrue(torch.equal(got, ref))
                self.assertEqual((report["hits"], report["fallback"]), (1, 1))

    def test_packed_attention(self):
        import backward_attn as impl

        from kohakumoss_kernels.backends.triton.attention import varlen as va

        mode = torch.get_float32_matmul_precision()
        self.addCleanup(torch.set_float32_matmul_precision, mode)
        torch.set_float32_matmul_precision("highest")
        parts = [1, 63, 64, 131, 1025]
        n, h = sum(parts), 24
        with torch.cuda.stream(torch.cuda.Stream()):
            q, k, v, dy = [
                torch.randn(
                    n, h, 128, device="cuda", generator=self.gen, dtype=torch.bfloat16
                )
                for _ in range(4)
            ]
            # Leave one interior image without gradient. No adjacent image
            # may contribute to any of its tokens.
            dy[64:128].zero_()
            cu = torch.tensor(
                [0, *itertools.accumulate(parts)], device="cuda", dtype=torch.int32
            )
            scale = 128**-0.5
            out = torch.empty_like(q)
            m, lg, delta = [
                torch.empty(h, n, device="cuda", dtype=torch.float32) for _ in range(3)
            ]
            va._run_fwd(
                dict(BM=128, BN=32, warps=4, stages=2),
                q,
                k,
                v,
                cu,
                max(parts),
                scale,
                out,
                m,
                lg,
            )
            args = q, k, v, dy, m, lg, delta, cu, max(parts), scale, out
            self.assertTrue(impl.eligible(args))
            self.assertFalse(impl.eligible((q.float(), *args[1:])))
            original = [torch.empty_like(q) for _ in range(3)]
            actual = [torch.empty_like(q) for _ in range(3)]
            va._run_fused(engine.FUSED_CONFIG, args, *original)
            # Simulate a successful timing gate, then run the real dispatcher
            # and kernel. A different upstream strategy must remain in use.
            report = dict(checks=[], hits=0, fallback=0)
            fallback = Mock()
            with (
                patch.object(engine, "probe_attention", return_value={"enabled": True}),
                patch.object(
                    va,
                    "_build_backward",
                    side_effect=[partial(va._run_fused, engine.FUSED_CONFIG), fallback],
                ),
            ):
                engine.install_attention(report)
                va._build_backward(args, None, *actual)(args, *actual)
                va._build_backward(args, None, *actual)(args, *actual)
            self.assertEqual((report["hits"], report["fallback"]), (1, 1))
            fallback.assert_called_once()
            for x in actual:
                self.assertEqual(x[64:128].count_nonzero().item(), 0)
            ref = dense_gradients(q, k, v, dy, parts, scale)
            before = engine.relative_errors(original, ref)
            after = engine.relative_errors(actual, ref)
            delta = engine.relative_errors(actual, original)
            print(
                "FP32 reference / native",
                before,
                "custom",
                after,
                "custom vs native",
                delta,
            )
            self.assertTrue(engine.acceptable(delta))
            for old, new in zip(before, after):
                self.assertLess(new, 0.01)
                self.assertLessEqual(new, old + 0.0002)


if __name__ == "__main__":
    unittest.main()
