"""CPU-only comparison with the real MOSS planner. No models or training."""

import gc
import json
import math
import sqlite3
import struct
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import core
import exposure
from PIL import Image
from token_packing import Packing

from kohakumoss_data.config import DataConfig
from kohakumoss_data.dataset import build_template, text_estimate
from kohakumoss_data.format.catalog import Catalog
from kohakumoss_data.resolution.geometry import Geometry
from kohakumoss_data.resolution.resize import ResizePlanner
from kohakumoss_data.scan.paths import scan_path
from kohakumoss_data.scan.runner import update
from kohakumoss_data.seeds import rng_of, text_hash
from kohakumoss_data.sources.folder import FolderSource


class ExposureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        self.cache = self.folder / "cache"
        self.v = core.defaults(
            dict(
                dataset=self.folder,
                steps=17,
                grad_acc=3,
                seed=11,
                max_tokens=160,
                caption_variants=3,
            )
        )
        exposure._recent.clear()

    def image(self, name, size=(64, 64), txt=None):
        path = self.folder / (name + ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size).save(path)
        if txt is not None:
            path.with_suffix(".txt").write_text(txt, encoding="utf8")
        return path

    def mixed(self):
        for i, side in enumerate(
            (64, 80, 96, 96, 112, 128, 144, 160, 176, 192, 208, 224)
        ):
            path = self.image(
                str(i), (side, side), "a, b_c, d, e, |||, f, g, h, %%, i, j"
            )
            if i % 2:
                path.with_suffix(".caption").write_text("caption " * i, encoding="utf8")
            if i % 3 == 0:
                path.with_suffix(".json").write_text(
                    json.dumps(dict(artist="artist", tags=["x", "y", "z"]))
                )

    def estimate(self, **options):
        result = exposure.estimate(self.v, **options)
        json.dumps(result, allow_nan=False)
        self.assertNotEqual(result["kind"], "unavailable", result["note"])
        return result

    def test_missing_or_empty(self):
        for folder in ("", self.folder, self.folder / "missing"):
            with self.subTest(folder=folder):
                d = exposure.estimate(dict(self.v, dataset=folder))
                self.assertEqual(d["kind"], "unavailable")
                self.assertIsNone(d["average"])
                self.assertTrue(d["note"])

    def test_unreadable_file_identifies_input(self):
        bad = self.folder / "invalid.png"
        bad.write_bytes(b"bad")
        self.assertIn("invalid.png", exposure.estimate(self.v)["note"])
        self.image("invalid").with_suffix(".json").write_text("{", encoding="utf8")
        self.assertIn("invalid.json", exposure.estimate(self.v)["note"])

    def test_count_tail_duplicate_and_gradient_accumulation(self):
        for i in range(5):
            self.image("9_example/" + str(i))
        self.v.update(batching="count", batch_size="2", steps="7")
        r = self.estimate(target="2.4")
        self.assertEqual((r["scanned"], r["images"], r["dropped"]), (5, 5, 0))
        self.assertEqual((r["perStep"], r["minBatch"], r["maxBatch"]), (6, 6, 6))
        self.assertEqual((r["total"], r["average"], r["epochSteps"]), (42, 8.4, 2 / 3))
        self.assertEqual(
            (r["targetSteps"], r["targetTotal"], r["targetAverage"]), (2, 12, 2.4)
        )
        self.assertIn("1 张", r["note"])
        self.v.update(batch_size="6")
        self.assertIn("不足一批", exposure.estimate(self.v)["note"])

    def test_decimal_target_and_invalid_values(self):
        for i in range(10):
            self.image(str(i))
        self.v.update(batching="count", batch_size="1", grad_acc="1")
        self.assertEqual(self.estimate(target="0.7")["targetSteps"], 7)
        for value in ("x", "NaN", "Infinity", "0", "-1", "1e8"):
            self.assertEqual(
                exposure.estimate(self.v, target=value)["kind"], "unavailable"
            )
        for name in ("steps", "grad_acc", "batch_size", "max_tokens", "target_area"):
            self.assertEqual(
                exposure.estimate(dict(self.v, **{name: "0"}))["kind"], "unavailable"
            )

    def test_overlong_drop_truncate_and_image_tokens(self):
        self.image("big", (256, 256))
        self.image("small")
        self.image("long", txt="a" * 1200)
        for policy, dropped in (("drop", 2), ("drop_tokens", 1), ("truncate_text", 1)):
            self.v.update(overlong=policy)
            r = self.estimate()
            self.assertEqual(r["images"], 3 - dropped)
            self.assertEqual(r["dropped"], dropped)
            self.assertEqual(r["captionTokens"], math.ceil(1200 / 3.5) + 12)
        self.v.update(overlong="drop", max_tokens="12")
        self.assertIn("全部图片", exposure.estimate(self.v)["note"])

    def assertPlanner(self, cat, text_lengths, window=None):
        seed = int(self.v["seed"])
        acc = int(self.v["grad_acc"])
        steps = int(self.v["steps"])
        planner = ResizePlanner(
            cat,
            Geometry(area=int(self.v["target_area"])),
            seed=seed,
            caption_variants=int(self.v["caption_variants"]),
            text_len=text_lengths,
            overlong=self.v["overlong"],
            max_tokens=int(self.v["max_tokens"]),
        )
        if window:
            planner._batch = Packing(window, {})
        r = self.estimate(target="9.5")
        self.assertEqual(r["kind"], "planned", r["note"])
        n = max(r["targetSteps"], steps)
        groups = [
            sum(len(planner.plan(i * acc + j, 0, 1).items) for j in range(acc))
            for i in range(n)
        ]
        self.assertEqual(
            (r["total"], r["minBatch"], r["maxBatch"]),
            (sum(groups[:steps]), min(groups[:steps]), max(groups[:steps])),
        )
        goal = math.ceil(9.5 * r["images"])
        stop = r["targetSteps"]
        self.assertLess(sum(groups[: stop - 1]), goal)
        self.assertGreaterEqual(sum(groups[:stop]), goal)
        self.assertEqual(r["targetTotal"], sum(groups[:stop]))
        self.assertEqual(r["average"], r["total"] / r["images"])
        self.assertEqual(r["perStep"], r["total"] / steps)

    def test_tokens_match_native_order_and_templates(self):
        self.mixed()
        cat = Catalog(list(FolderSource(str(self.folder)).scan()))
        for caption, tmpl in (
            ("tags", dict(template="tags", keep=[])),
            ("nl", dict(template="nl")),
            (
                "mix_nl",
                dict(template="mix", p_nl=1, tags=dict(template="tags", keep=[])),
            ),
        ):
            self.v.update(caption=caption)
            estimates = text_estimate(DataConfig(), cat, [build_template(tmpl)])
            self.assertEqual(self.estimate()["captionTokens"], int(estimates.max()))
            for policy in ("drop", "truncate_text", "drop_tokens"):
                self.v.update(overlong=policy)
                with self.subTest(caption=caption, policy=policy):
                    self.assertPlanner(cat, lambda i, v: int(estimates[i]))

    def test_adaptive_uses_cached_variants_and_native_packer(self):
        self.mixed()
        self.v.update(token_plan="adaptive", pack_window="8")
        self.assertEqual(self.estimate()["kind"], "estimated")
        cfg = dict(
            text_encoder_id="qwen3.5-9b",
            text_encoder_spec="bf16/int8/g0/src:int8-convrot256",
            cache_dtype="bf16",
        )
        self.cache.mkdir()
        (self.cache / "text.settings.json").write_text(json.dumps([cfg]))
        cat = Catalog(list(FolderSource(str(self.folder)).scan()))
        tpl = build_template(
            dict(template="mix", p_nl=1, tags=dict(template="tags", keep=[]))
        )
        cache = {}
        lengths = {}
        for i in range(len(cat)):
            for v in range(3):
                phrase = tpl.render(cat[i], rng_of("caption", 11, i, v))
                key = text_hash(
                    "text",
                    cfg["text_encoder_id"] + "/" + cfg["text_encoder_spec"],
                    "bf16",
                    phrase,
                )
                lengths[i, v] = cache.setdefault(key, (len(cache) * 7) % 53 + 9)
        blob = (
            struct.pack("<I", len(cache))
            + b"".join(map(bytes.fromhex, cache))
            + struct.pack(f"<{len(cache)}i", *cache.values())
        )
        with closing(sqlite3.connect(self.cache / "text.db")) as db:
            db.execute("CREATE TABLE kv(key BLOB PRIMARY KEY,value BLOB)")
            db.execute("INSERT INTO kv VALUES(?,?)", (b"idx:lengths", blob))
            db.commit()
        self.assertPlanner(cat, lambda i, v: lengths[i, v], 8)
        self.v.update(cache="online")
        self.assertEqual(exposure.estimate(self.v)["kind"], "unavailable")

    def test_plan_reuse_in_fresh_process_and_refresh(self):
        path = self.image("猫", txt="private caption")
        r = self.estimate()
        exposure._recent.clear()
        self.v.update(steps="100", max_tokens="64")
        with patch.object(exposure, "_walk", side_effect=AssertionError("rescan")):
            second = self.estimate(previous=r["plan"])
        self.assertEqual(second["total"], 300)
        self.assertEqual(second["plan"], r["plan"])
        path.with_suffix(".txt").write_text("zzz" * 40, encoding="utf8")
        self.assertGreater(
            self.estimate(refresh=True, previous=r["plan"])["captionTokens"],
            r["captionTokens"],
        )
        self.image("new")
        self.assertEqual(self.estimate(previous=r["plan"])["images"], 2)
        exposure._recent.clear()
        self.assertEqual(self.estimate(previous="not valid")["images"], 2)
        self.assertFalse(self.cache.exists())

    def test_committed_catalog_tombstones_and_read_only(self):
        self.mixed()
        source = FolderSource(str(self.folder))
        meta = dict(source="folder", path=str(self.folder), txt_as="tags")
        path = Path(scan_path(str(self.cache), meta))
        path.parent.mkdir(parents=True)
        update(source, str(path), False, 0, "folder")
        # Release the upstream vault's cyclic references and checkpoint WAL,
        # as when the cache-building subprocess exits.
        gc.collect()
        cat = Catalog(list(source.scan()))
        estimates = text_estimate(
            DataConfig(),
            cat,
            [
                build_template(
                    dict(template="mix", p_nl=1, tags=dict(template="tags", keep=[]))
                )
            ],
        )
        deleted = 1
        (self.folder / cat[deleted].locator).unlink()
        cat.weight[deleted] = 0
        before = {p: p.stat().st_mtime_ns for p in self.folder.rglob("*")}
        with patch.object(
            exposure, "_probe", side_effect=AssertionError("unexpected image probe")
        ):
            self.assertPlanner(cat, lambda i, v: int(estimates[i]))
        self.assertEqual(
            {p: p.stat().st_mtime_ns for p in self.folder.rglob("*")}, before
        )

    def test_large_constant_plan_and_bounded_variable_plan(self):
        self.image("a")
        self.v.update(steps="100000000", grad_acc="5", max_tokens="56")
        r = self.estimate(target="1000000")
        self.assertEqual(
            (r["total"], r["targetSteps"], r["kind"]), (500000000, 200000, "planned")
        )
        self.image("b")
        self.image("c", (128, 128))
        r = self.estimate(target="1000000", refresh=True)
        self.assertEqual(r["kind"], "estimated")
        self.assertLessEqual(r["targetSteps"], 600000)


if __name__ == "__main__":
    unittest.main()
