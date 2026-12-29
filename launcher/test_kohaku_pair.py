"""Small CPU invariants for paired LoRA optimization, without a model or an image."""

import copy
import io
import unittest
import torch

import kohaku_pair as kp


def make_group(shapes=((3, 7, 9), (3, 7, 9), (2, 6, 11)), device="cpu"):
    gen = torch.Generator(device=device).manual_seed(8713)
    data = {}
    for i, (r, n, m) in enumerate(shapes):
        name = f"lora_unet_layers_{i}_proj_q"
        data[name + kp.DOWN] = torch.nn.Parameter(
            torch.randn((r, n), generator=gen, device=device) * 0.01
        )
        data[name + kp.UP] = torch.nn.Parameter(torch.zeros((m, r), device=device))
    names = sorted(data, reverse=True)  # never infer a pair from adjacent positions
    return dict(
        params=[data[n] for n in names], names=names, lr=1e-4, weight_decay=0.01
    )


def advance(opt, seed):
    g = torch.Generator().manual_seed(seed)
    for param in opt.param_groups[0]["params"]:
        param.grad = torch.randn(param.shape, generator=g) * 0.01
    opt.step()


class TestPair(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(1024)
        self.a, self.b, self.u, self.v = [
            torch.randn(s, generator=self.gen, dtype=torch.float64)
            for s in [(4, 3, 7), (4, 9, 3)] * 2
        ]

    def test_exact_first_order_product_and_horizontal_projection(self):
        a, b, u, v = self.a, self.b, self.u, self.v
        un, vn = kp.directions(a, b, u, v, balance=0.0)
        torch.testing.assert_close(b @ un + vn @ a, b @ u + v @ a)
        torch.testing.assert_close((a * un).mean(-1), (b * vn).mean(-2))

    def test_pure_cancelling_direction(self):
        a, b = self.a, self.b
        x, y = kp.directions(a, b, 2 * a, -2 * b)
        torch.testing.assert_close(x, torch.zeros_like(x))
        torch.testing.assert_close(y, torch.zeros_like(y))

    def test_rank_energy_of_real_outer_products(self):
        a, b, u, v = self.a, self.b, self.u, self.v
        v[:, :, 0] *= 50

        def energy(u, v):
            d = torch.einsum("nmr,nrk->nrmk", b, u) + torch.einsum(
                "nmr,nrk->nrmk", v, a
            )
            return d.square().sum((2, 3))

        un, vn = kp.directions(a, b, u, v)
        initial = energy(u, v)
        final = energy(un, vn)
        torch.testing.assert_close(initial.sum(-1), final.sum(-1))
        self.assertTrue((final[:, 0] < initial[:, 0]).all())
        scale, _ = kp.factors(a, b, u, v)
        self.assertTrue(
            ((scale >= 0.9 / 1.1 - 1e-8) & (scale <= 1.1 / 0.9 + 1e-8)).all()
        )

    def test_zero_and_one_sided_inputs(self):
        for a, b, u, v in [
            (self.a, None, None, self.v),
            (None, None, self.u, self.v),
            (None, None, None, None),
        ]:
            tensors = [
                x if x is not None else torch.zeros_like(t)
                for x, t in zip([a, b, u, v], [self.a, self.b, self.u, self.v])
            ]
            x, y = kp.directions(*tensors)
            self.assertTrue(torch.isfinite(x).all() and torch.isfinite(y).all())

    def test_disabled_matches_adamw_with_lr_change(self):
        g = make_group()
        ref = copy.deepcopy(g["params"])
        opt = kp.KohakuPair([g], balance=0.0, projection=0.0)
        stock = torch.optim.AdamW(
            ref, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, foreach=False
        )
        for i in range(15):
            if i == 5:
                for obj in (stock, opt):
                    obj.param_groups[0]["lr"] = 3e-5
            for obj in (stock, opt):
                advance(obj, 160 + i)
            for l, r in zip(ref, g["params"]):
                torch.testing.assert_close(l, r, rtol=1e-5, atol=1e-8)
                for k in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(stock.state[l][k], opt.state[r][k])

    def test_checkpoint_exact_resume_and_wrong_optimizer(self):
        g = make_group()
        opt = kp.KohakuPair([g])
        for seed in range(4):
            advance(opt, seed)
        data = io.BytesIO()
        torch.save(opt.state_dict(), data)
        data.seek(0)
        g2 = copy.deepcopy(g)
        resumed = kp.KohakuPair([g2])
        resumed.load_state_dict(torch.load(data, weights_only=True))
        for seed in range(4, 9):
            advance(opt, seed)
            advance(resumed, seed)
        for l, r in zip(g["params"], g2["params"]):
            self.assertTrue(torch.equal(l, r))
            for name in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(opt.state[l][name], resumed.state[r][name]))
            self.assertEqual(resumed.state[r]["step"], 9)
        bad = copy.deepcopy(opt.state_dict())
        bad["param_groups"][0]["names"].reverse()
        with self.assertRaisesRegex(ValueError, "不匹配"):
            resumed.load_state_dict(bad)
        with self.assertRaisesRegex(ValueError, "不匹配"):
            resumed.load_state_dict(torch.optim.AdamW(g2["params"]).state_dict())

    def test_orphan_pair_and_split_group_are_rejected(self):
        g = make_group()
        g["names"][0] = "other.proj.weight"
        with self.assertRaises(ValueError):
            kp.KohakuPair([g])
        with self.assertRaises(ValueError):
            kp.KohakuPair([make_group()], balance=1.2)

    def test_missing_grad_validated_before_touching_earlier_pairs(self):
        g = make_group()
        opt = kp.KohakuPair([g])
        before = [p.detach().clone() for p in g["params"]]
        for p in g["params"][:-1]:
            p.grad = torch.ones_like(p)
        with self.assertRaisesRegex(ValueError, "梯度"):
            opt.step()
        self.assertFalse(opt.state)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, g["params"])))
        for p in g["params"]:
            p.grad = None
        opt.step()
        self.assertFalse(opt.state)

    def test_trainer_path_and_schedule(self):
        from kohakumoss.training.optim.optimizers.factory import OPTIMIZERS
        from kohakumoss.training.optim.schedule import build_schedule
        from kohakumoss_common.registry import build

        g = make_group()
        opt = build(
            "kohaku_pair.build",
            OPTIMIZERS,
            groups=[g],
            device=torch.device("cpu"),
            lr=1e-4,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        self.assertIsInstance(opt, kp.KohakuPair)
        sched = build_schedule(opt, dict(mode="cosine", warmup=2, end=-1), 6)
        for i in range(6):
            advance(opt, i)
            sched.step()
        self.assertTrue(all(torch.isfinite(p).all() for p in g["params"]))
        self.assertLess(opt.param_groups[0]["lr"], 1e-4)


if __name__ == "__main__":
    unittest.main()
