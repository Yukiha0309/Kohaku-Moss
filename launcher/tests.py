"""Local, model-free regression checks. Run .venv/Scripts/python.exe -B launcher/tests.py."""

import tempfile
import unittest
from pathlib import Path

import core


class Tests(unittest.TestCase):
    def make_model(self, td, v):
        import torch
        from safetensors.torch import save_file

        (Path(td) / "diffusion_models").mkdir()
        save_file(
            {
                f"layers.{i}.proj.ffn_down.weight": torch.zeros(
                    4, 8, dtype=torch.bfloat16
                )
                for i in range(4)
            },
            Path(td) / "diffusion_models" / v["transformer"],
        )

    def test_backward_options(self):
        with tempfile.TemporaryDirectory() as td:
            v = core.defaults(
                dict(
                    weights=td,
                    dataset=td,
                    output=td,
                    base_precision="int8",
                    transformer="base_bf16.safetensors",
                    int8_compute="on",
                    int8_dgrad="int8",
                    precision="bf16",
                    kernel="auto",
                )
            )
            self.make_model(td, v)
            self.assertEqual((v["dx_kernel"], v["attn_grad"]), ("off", "off"))
            v.update(dx_kernel="verified", attn_grad="verified", compare_formats="on")
            core.config(v)
            for bad in (
                dict(int8_compute="off"),
                dict(int8_dgrad="16bit"),
                dict(dx_kernel="force"),
                dict(attn_grad="force"),
                dict(kernel="eager"),
            ):
                with self.assertRaises(ValueError):
                    core.config(dict(v, **bad))
            cases = dict(core.trials(v, True))
            self.assertEqual(
                cases["原生反向"], dict(v, dx_kernel="off", attn_grad="off")
            )
            for form in cases.values():
                core.config(form)

    def test_backward_gates(self):
        from unittest.mock import patch

        import backward_engine as engine

        self.assertTrue(engine.acceptable([0, 0.0002, 0]))
        for bad in (
            [0, 0],
            [0, 0, 0.000201],
            [0, float("nan"), 0],
            [float("inf"), 0, 0],
        ):
            self.assertFalse(engine.acceptable(bad))
        self.assertTrue(engine.faster(1, 0.96))
        self.assertFalse(engine.faster(1, 0.97))
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(engine.torch.cuda, "is_available", return_value=False),
            patch.object(engine.atexit, "register"),
            patch.object(engine, "install_mm") as mm,
        ):
            engine.install(td, dict(dx_kernel=True))
            mm.assert_not_called()
            data = core.json.loads((Path(td) / "backward.json").read_text())
            self.assertEqual(data["dx_kernel"]["hits"], 0)
            self.assertIn("reason", data["dx_kernel"])
            self.assertNotIn("attn_grad", data)

    def test_acceleration_options(self):
        import adaptive

        with tempfile.TemporaryDirectory() as td:
            v = core.defaults(
                dict(
                    weights=td,
                    dataset=td,
                    output=td,
                    stream_override="ring",
                    transformer="base_bf16.safetensors",
                )
            )
            self.make_model(td, v)
            self.assertEqual(v["cuda_rows"], "off")
            with self.assertRaises(ValueError):
                core.config(dict(v, cuda_rows="verified"))
            v.update(int8_compute="on", cuda_rows="verified", compare_formats="on")
            cases = core.trials(v, True)
            self.assertTrue(any(k == "原生行量化" for k, _ in cases))
            for _, form in cases:
                core.config(form)
            v.update(protect="adaptive")
            adaptive.validate(v)
            for bad in (
                dict(cache="online"),
                dict(bf16_mib="-1"),
                dict(int8_compute="off"),
                dict(algorithm="full"),
                dict(stream_override="none"),
            ):
                with self.assertRaises(ValueError):
                    adaptive.validate(dict(v, **bad))
            with self.assertRaises(ValueError):
                core.trials(v, True)

    def test_sensitivity_key(self):
        from adaptive import signature

        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "w"
            model.write_bytes(b"abc")
            v = core.defaults()
            info = dict(workload="ABC", images=16)
            key = signature(v, model, info)
            self.assertEqual(
                key, signature(dict(v, bf16_mib="1", stream_resident="7"), model, info)
            )
            self.assertNotEqual(
                key, signature(dict(v, int8_dgrad="16bit"), model, info)
            )
            self.assertNotEqual(key, signature(v, model, dict(info, workload="XYZ")))
            model.write_bytes(b"abcd")
            self.assertNotEqual(key, signature(v, model, info))

    def test_calibration_budget(self):
        from adaptive import MIB, PARTS, choose

        rows = [
            dict(index=i, part=p, output=1, gradient=2, elements=3 * MIB, tokens=64)
            for i in range(5)
            for p in PARTS
        ]
        data = dict(key="demo", rows=rows, steps=2, pool=16, depth=5)
        rows[6]["gradient"] = 12
        rows[4]["output"] = 7
        a = choose(data, 6, 5)
        self.assertEqual(
            a["selected"], ["layers.1.proj.q", "layers.0.proj.ffn_up_gate"]
        )
        b = choose(data, 6, 2)
        self.assertEqual(b["extra"], 6)
        self.assertEqual(len(b["selected"]), 5)
        self.assertEqual(choose(data, 6, 2)["mask"], b["mask"])
        with self.assertRaises(ValueError):
            choose(data, 1, 5)
        with self.assertRaises(ValueError):
            choose(dict(data, rows=rows[:-1]), 6, 5)
        rows[0]["output"] = float("nan")
        with self.assertRaises(ValueError):
            choose(data, 6, 5)

    def test_heterogeneous_ring(self):
        import torch
        from adaptive import packed_ring

        from kohakumoss.offload.weights.streaming.ring import SlotRing

        class Copier:
            def copy(self, src, dst, slot, index):
                for key, t in src.items():
                    dst[key].copy_(t)

            def wait(self, slot):
                pass

            mark_free = wait

        host = [
            {"proj.k": torch.full((7, 9), i, dtype=torch.bfloat16)}
            if i % 2
            else {
                "proj.k:q": torch.full((7, 9), i, dtype=torch.int8),
                "proj.k:scale": torch.full((7,), i + 0.5),
            }
            for i in range(6)
        ]
        for n, keep in [(2, 0), (4, 2), (6, 6)]:
            ring = packed_ring(SlotRing)(
                host, {}, "cpu", n, keep, Copier(), {"loads": 0}
            )
            self.assertEqual(len(ring.storages()), n)
            order = [4, 2, 0, 1, 3, 5, 4, 3, 2, 1, 0]
            for i, j in zip(order, order[1:]):
                ring.ensure(i)
                ring.prefetch(j)
                for k, x in host[i].items():
                    self.assertTrue(torch.equal(ring.slot(i, k), x))
                self.assertEqual(len(ring.slot_of), len(set(ring.slot_of.values())))
                ring.release(i)

    def test_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            v = core.defaults(
                dict(
                    dataset=td,
                    weights=td,
                    output=td,
                    sample_every="50",
                    sample_at_start="on",
                    int8_compute="on",
                    kernel="eager",
                )
            )
            cfg, path = core.config(v)
            self.assertEqual(cfg["METRICS_LEVEL"], "debug")
            self.assertTrue(cfg["INT8_COMPUTE"])
            self.assertEqual(cfg["SAMPLE_BATCH"], 2)
            self.assertTrue(cfg["SAMPLE_AT_START"])
            self.assertEqual(cfg["KERNELS"], {"attention_varlen": "eager"})
            self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                core.config(dict(v, run_name="../unsafe"))
            with self.assertRaises(ValueError):
                core.config(dict(v, init_from=td))
            trials = core.trials(v, True)
            self.assertEqual(len(trials), 6)
            self.assertEqual(trials[0][1], v)

    def test_peaks_are_not_the_last_row(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            rows = [
                dict(
                    step=i,
                    vram_device=x,
                    vram_cached=3.5,
                    vram_allocated=5,
                    vram_peak_alloc=x - 1,
                )
                for i, x in enumerate([9, 11, 10])
            ]
            (path / "metrics.jsonl").write_text(
                "\n".join(map(core.json.dumps, rows)) + '\n{"step":'
            )
            r = core.summary(path, {"STEPS": 2})
            self.assertEqual(
                (r["peak"], r["devicePeak"], r["last"]["vram_cached"]), (10, 11, 3.5)
            )
            self.assertIsNone(r["reserved"])

    def test_no_warmup_no_bad_result(self):
        rows = [
            dict(step=i, step_time=t, tokens_per_s=100 / t, samples_per_s=1 / t, loss=1)
            for i, t in enumerate([50, 2, 4, 3], 1)
        ]
        self.assertEqual(core.measured(rows, 4)["step_time"], 3)
        with self.assertRaises(ValueError):
            core.measured(rows[:-1], 4)
        rows[3]["skipped_steps"] = 1
        with self.assertRaises(ValueError):
            core.measured(rows, 4)

    def test_recommendation(self):
        rows = [
            dict(id=i, ok=ok, devicePeak=mem, peak=mem - 1, tokens_per_s=s)
            for i, (ok, mem, s) in enumerate(
                [(True, 7, 10), (True, 8, 12), (True, 9.7, 14), (False, 2, 1000)]
            )
        ]
        self.assertEqual(
            core.recommendations(rows, 10), dict(eco=0, balanced=1, speed=2)
        )
        self.assertEqual(core.recommendations(rows[-1:], 10), {})

    def test_rank_budget(self):
        import layer_plan

        r = layer_plan.stratify(list(range(42)), 32)
        self.assertEqual(sum(r), 42 * 32)
        self.assertEqual(set(r), {24, 32, 40})
        self.assertEqual(layer_plan.stratify([2] * 8, 32), [32] * 8)
        with self.assertRaises(ValueError):
            layer_plan.stratify([1, 2, 3], 3)

    def test_screened_candidates(self):
        import precision_lab

        options = core.defaults(
            dict(weights="", transformer="test_bf16.safetensors", compare_formats="on")
        )
        cases = core.trials(options, True)
        self.assertEqual(
            {precision_lab.mode(c) for _, c in cases}, set(precision_lab.MODES)
        )
        self.assertEqual(len(cases), 9)
        found = [
            dict(
                id=i,
                ok=True,
                peak=3,
                devicePeak=4,
                eligible=i == 0,
                tokens_per_s=10 + i,
            )
            for i in (0, 1)
        ]
        self.assertEqual(core.recommendations(found, 12)["speed"], 0)
        self.assertEqual(core.recommendations(found[1:], 12), {})

    def test_materials(self):
        from unittest.mock import patch

        import dataset_lab as ds
        from PIL import Image

        with tempfile.TemporaryDirectory() as td, patch.object(ds, "STATE", Path(td)):
            root = Path(td) / "全身 素材"
            root.mkdir()
            folder = Path(td) / "20261229-111111-abcd1234"
            folder.mkdir()
            for name, color in [
                ("a", "red"),
                ("b", "red"),
                ("c", "blue"),
                ("d", "#fe0201"),
                ("e", "green"),
            ]:
                Image.new("RGB", (70, 90), color).save(root / (name + ".png"))
                if name != "e":
                    (root / (name + ".txt")).write_text(
                        "alice, uniform, outdoor, full body", encoding="utf8"
                    )
            (root / "bad.jpg").write_bytes(b"invalid")
            old = {f.name: ds.digest(f) for f in root.iterdir()}
            kw = dict(progress=lambda *_: None, stop=lambda: None)
            v = core.defaults(
                dict(
                    dataset=str(root),
                    txt_as="tags",
                    caption="tags",
                    trigger="alice",
                    split_pct="20",
                )
            )
            first = ds.scan(v, folder, **kw)
            self.assertEqual(
                (
                    first["unique"],
                    first["duplicates"],
                    first["invalid"],
                    first["triggerHits"],
                ),
                (4, 1, 1, 3),
            )
            self.assertEqual(first["stats"]["近似"], 1)
            self.assertEqual(first["stats"]["缺标注"], 1)
            args = dict(scan=first["id"], destination=td)
            result = ds.page(dict(args, query="uniform"))
            self.assertEqual(result["count"], 4)
            self.assertTrue(result["rows"][0]["thumb"])
            self.assertEqual(
                len(
                    {
                        r["split"]
                        for r in result["rows"]
                        if r["file"] in ("a.png", "d.png")
                    }
                ),
                1,
            )
            full = ds.split(args, **kw)
            self.assertEqual(full["counts"], {"train": 3, "val": 1})
            select = ds.split(dict(args, query="uniform", subset=True), **kw)
            self.assertEqual(select["counts"], {"selected": 3})
            self.assertEqual(old, {f.name: ds.digest(f) for f in root.iterdir()})
            with self.assertRaises(ValueError):
                ds.split(dict(args, destination=str(root)), **kw)
            (root / "c.txt").write_text("other")
            with self.assertRaises(ValueError):
                ds.split(args, **kw)
            again = ds.scan(v, folder, **kw)
            self.assertEqual(again["delta"]["annotations"], 1)
            self.assertEqual(again["reused"], 5)
            with self.assertRaises(ValueError):
                ds.page(dict(scan="../unsafe"))


if __name__ == "__main__":
    unittest.main()
