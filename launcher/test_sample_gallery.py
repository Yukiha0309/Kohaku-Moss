"""Synthetic, CPU-only checks for the read-only sample gallery."""

import base64
import io
import json
import os
import stat
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sample_gallery as gallery
from PIL import Image, PngImagePlugin


class SampleGalleryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name).resolve() / "测试 输出"
        self.samples = self.run_dir / "samples"
        self.samples.mkdir(parents=True)

    def step(self, number):
        path = self.samples / f"step_{number:08d}"
        path.mkdir(exist_ok=True)
        return path

    def png(self, path, size=(32, 48)):
        with Image.new("RGBA", size, (60, 80, 100, 255)) as im:
            meta = PngImagePlugin.PngInfo()
            meta.add_text("author", "private metadata")
            im.save(path, format="PNG", pnginfo=meta)
        return path

    def settings(self, directory, prompts, seeds):
        (directory / "settings.json").write_text(
            json.dumps(dict(prompts=prompts, seeds=seeds)), encoding="utf-8"
        )

    def scan(self):
        return gallery.index(self.run_dir)

    def previews(self, step, names, large=False):
        response = gallery.images(self.run_dir, step, names, large)
        self.assertEqual(response["step"], step)
        self.assertLess(len(json.dumps(response)), 6_000_000)
        for entry in response["images"]:
            prefix, encoded = entry["src"].split(",", 1)
            self.assertEqual(prefix, "data:image/jpeg;base64")
            with Image.open(
                io.BytesIO(base64.b64decode(encoded, validate=True))
            ) as image:
                image.load()
                self.assertEqual(image.format, "JPEG")
                self.assertEqual(image.size, (entry["width"], entry["height"]))
                self.assertLessEqual(max(image.size), 2560 if large else 480)
                self.assertNotIn("author", image.info)
        return response["images"]

    def test_missing_empty_and_unrelated_files(self):
        empty = dict(rounds=[], count=0, grid=None, truncated=False)
        self.assertEqual(gallery.index(self.run_dir / "missing"), empty)
        self.assertEqual(self.scan(), empty)
        self.assertEqual(self.previews(0, ["000.png"]), [])
        self.png(self.step(0) / "preview.png")
        self.png(self.step(1) / "000.png.tmp")
        other = self.samples / "step_12.extra"
        other.mkdir()
        self.png(other / "000.png")
        self.assertEqual(self.scan(), empty)

    def test_numeric_order_baseline_metadata_and_grid(self):
        baseline = self.step(0)
        self.png(baseline / "000.png")
        self.png(self.step(9) / "000.png")
        newest = self.samples / "step_10"
        newest.mkdir()
        self.png(newest / "002.png", (72, 48))
        self.png(newest / "000.png", (20, 31))
        self.settings(newest, ["雨", "未完成", "晴"], [11, 22, 33])
        self.png(newest / "sheet.png")
        self.png(self.samples / "grid.png")
        with patch.object(gallery.Image, "open", side_effect=AssertionError("decoded")):
            result = self.scan()
        self.assertEqual(result["count"], 4)
        self.assertFalse(result["truncated"])
        self.assertEqual([r["step"] for r in result["rounds"]], [10, 9, 0])
        first, _, last = result["rounds"]
        self.assertTrue(last["baseline"])
        self.assertFalse(first["baseline"])
        self.assertEqual(first["sheet"]["name"], "sheet.png")
        self.assertEqual(result["grid"]["name"], "grid.png")
        self.assertEqual(
            [
                (f["index"], f["prompt"], f["seed"], f["width"], f["height"])
                for f in first["files"]
            ],
            [(0, "雨", 11, 20, 31), (2, "晴", 33, 72, 48)],
        )
        self.assertEqual(
            self.previews(-1, ["grid.png"])[0]["rev"], result["grid"]["rev"]
        )
        self.assertEqual(
            self.previews(10, ["sheet.png"])[0]["rev"], first["sheet"]["rev"]
        )
        self.assertNotIn(str(self.run_dir), json.dumps(result, ensure_ascii=False))

    def test_canonical_step_wins_over_legacy_alias(self):
        directory = self.samples / "step_1"
        directory.mkdir()
        self.png(directory / "000.png", (30, 30))
        self.png(self.step(1) / "000.png", (60, 60))
        self.assertEqual(self.scan()["count"], 1)
        self.assertEqual(self.scan()["rounds"][0]["files"][0]["width"], 60)
        with patch.object(gallery, "_steps", side_effect=AssertionError("rescanned")):
            self.assertEqual(self.previews(1, ["000.png"])[0]["width"], 60)

    def test_truncated_image_and_settings_are_retried(self):
        directory = self.step(3)
        f = self.png(directory / "000.png")
        complete = f.read_bytes()
        (directory / "settings.json").write_text('{"seeds": [', encoding="utf-8")
        for part in [b"", complete[:20], complete[:-1]]:
            f.write_bytes(part)
            self.assertEqual(self.scan()["count"], 0)
            self.assertEqual(self.previews(3, [f.name]), [])
        f.write_bytes(complete)
        item = self.scan()["rounds"][0]["files"][0]
        self.assertEqual(item["prompt"], "")
        self.assertIsNone(item["seed"])
        self.settings(directory, ["sun"], [99])
        refreshed = self.scan()["rounds"][0]["files"][0]
        self.assertEqual(refreshed["seed"], 99)
        self.assertEqual(refreshed["prompt"], "sun")
        self.assertEqual(refreshed["rev"], item["rev"])

    def test_seed_precision_and_malformed_fields(self):
        directory = self.step(1)
        seeds = [2**53 - 1, 2**53, 2**64 - 1, -(2**63), "234", False, 2**65, []]
        for i in range(len(seeds)):
            self.png(directory / f"{i:03d}.png")
        self.settings(directory, [False, {}, None, "\ud801"], seeds)
        rows = self.scan()["rounds"][0]["files"]
        self.assertEqual(
            [f["seed"] for f in rows],
            [
                2**53 - 1,
                str(2**53),
                str(2**64 - 1),
                str(-(2**63)),
                234,
                None,
                None,
                None,
            ],
        )
        self.assertEqual(rows[0]["prompt"], "")
        json.dumps(rows, ensure_ascii=False).encode("utf-8")

    def test_invalid_png_and_pixel_limits(self):
        directory = self.step(2)
        f = self.png(directory / "000.png")
        raw = bytearray(f.read_bytes())
        raw[16:24] = struct.pack(">II", 20_000, 20_000)
        raw[29:33] = struct.pack(">I", zlib.crc32(raw[12:29]))
        f.write_bytes(raw)
        (directory / "001.png").write_bytes(b"not an image")
        self.assertEqual(self.scan()["count"], 0)
        self.assertEqual(self.previews(2, ["000.png", "001.png"]), [])
        self.png(f)
        with patch.object(gallery, "_MAX_FILE", 5):
            self.assertEqual(self.scan()["count"], 0)
            self.assertEqual(self.previews(2, ["000.png"]), [])

    def test_bad_pixel_data_does_not_hide_other_images(self):
        directory = self.step(1)
        f = self.png(directory / "000.png")
        data = bytearray(f.read_bytes())
        data[data.index(b"IDAT") + 4] ^= 255
        f.write_bytes(data)
        self.png(directory / "001.png")
        result = self.previews(1, ["000.png", "001.png"])
        self.assertEqual([e["name"] for e in result], ["001.png"])

    def test_preview_size_selection_and_no_disk_cache(self):
        directory = self.step(12)
        f = self.png(directory / "000.png", (3200, 1600))
        self.png(directory / "001.png", (64, 96))
        self.png(directory / "002.png", (80, 100))
        before = {f: f.stat().st_mtime_ns for f in directory.iterdir()}
        batch = self.previews(12, ["001.png", "000.png", "001.png", "003.png"])
        self.assertEqual(
            [(v["width"], v["height"]) for v in batch], [(64, 96), (480, 240)]
        )
        big = self.previews(12, [f.name], True)[0]
        self.assertEqual((big["width"], big["height"]), (2560, 1280))
        self.assertEqual(batch[1]["rev"], big["rev"])
        self.assertEqual(before, {f: f.stat().st_mtime_ns for f in directory.iterdir()})
        self.png(f, (100, 100))
        self.assertNotEqual(self.previews(12, [f.name])[0]["rev"], big["rev"])

    def test_noisy_preview_message_limits(self):
        directory = self.step(4)
        names = [f"{i:03d}.png" for i in range(12)]
        with Image.effect_noise((480, 480), 150) as noise:
            for name in names:
                noise.save(directory / name)
        self.assertEqual(len(self.previews(4, names)), 12)
        with Image.effect_noise((2560, 2560), 150) as noise:
            noise.save(directory / names[0])
        self.assertEqual(len(self.previews(4, names[:1], True)), 1)

    def test_index_caps_escaped_metadata_and_counts_all_singles(self):
        for i in (1, 2, 3):
            directory = self.step(i)
            self.png(directory / "000.png")
            self.settings(directory, ["🧪" * 200], [2])
        with patch.object(gallery, "_MESSAGE", 5500):
            result = self.scan()
        self.assertTrue(result["truncated"])
        self.assertEqual(result["count"], 3)
        self.assertEqual([r["step"] for r in result["rounds"]], [3])
        self.assertLess(len(json.dumps(result)), 5500)
        self.settings(self.step(3), ["a" * 20_000], [1])
        limited = self.scan()
        self.assertTrue(limited["truncated"])
        self.assertLessEqual(len(limited["rounds"][0]["files"][0]["prompt"]), 4097)

    def test_untrusted_names_and_wrong_round_are_rejected_before_io(self):
        for name in [
            "../../000.png",
            r"..\000.png",
            r"C:\000.png",
            "/000.png",
            "000.png:foo",
            "settings.json",
            "000.jpg",
            "000.png\x00",
            "000.png\n",
            "grid.png",
            0,
            None,
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                gallery.images(self.run_dir, 1, [name])
        for args in [
            (-2, []),
            (True, []),
            (2**63, []),
            ("1", []),
            (-1, ["sheet.png"]),
            (1, "000.png"),
            (1, ["000.png"] * 13),
            (2, ["000.png", "001.png"], True),
            (0, ["000.png"], 1),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                gallery.images(self.run_dir, *args)

    def test_hardlinks_to_external_data_are_excluded(self):
        directory = self.step(1)
        outside = self.png(self.run_dir / "outside.png")
        os.link(outside, directory / "000.png")
        self.assertEqual(self.scan()["count"], 0)
        self.assertEqual(self.previews(1, ["000.png"]), [])
        self.png(directory / "001.png")
        self.settings(self.run_dir, ["a", "private"], [10, 20])
        os.link(self.run_dir / "settings.json", directory / "settings.json")
        self.assertEqual(self.scan()["rounds"][0]["files"][0]["prompt"], "")

    def test_junction_or_symlink_directory_is_excluded(self):
        directory = self.run_dir / "elsewhere"
        directory.mkdir()
        self.png(directory / "000.png")
        target = self.samples / "step_00000001"
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(directory), str(target))
        else:
            target.symlink_to(directory, target_is_directory=True)
        self.assertEqual(self.scan()["count"], 0)
        self.assertEqual(self.previews(1, ["000.png"]), [])

    def test_file_symbolic_link_is_excluded(self):
        target = self.png(self.run_dir / "outside.png")
        link = self.step(1) / "000.png"
        try:
            link.symlink_to(target)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # Windows without Developer Mode: emulate just the link's lstat
            # result, using a readable PNG to detect an accidental open.
            self.png(link)
            original = Path.lstat

            def linked(path):
                if path == link:
                    return SimpleNamespace(st_mode=stat.S_IFLNK)
                return original(path)

            simulated = patch.object(Path, "lstat", linked)
            simulated.start()
            self.addCleanup(simulated.stop)
        self.assertEqual(self.scan()["count"], 0)
        self.assertEqual(self.previews(1, [link.name]), [])

    def test_windows_reparse_file_is_skipped_before_opening(self):
        link = self.png(self.step(1) / "000.png")
        original = Path.lstat

        def reparse(path):
            if path == link:
                return SimpleNamespace(
                    st_mode=stat.S_IFREG,
                    st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                )
            return original(path)

        with (
            patch.object(Path, "lstat", reparse),
            patch.object(
                gallery,
                "_opener",
                side_effect=AssertionError("followed a reparse point"),
            ),
        ):
            self.assertEqual(self.scan()["count"], 0)
            self.assertEqual(self.previews(1, [link.name]), [])

    def test_replacement_between_stat_and_open_is_excluded(self):
        target = self.png(self.step(7) / "000.png")
        other = self.png(self.run_dir / "other.png", (80, 100))
        opener = gallery._opener

        def substitute(path, flags):
            os.replace(other, path)
            return opener(path, flags)

        with patch.object(gallery, "_opener", side_effect=substitute):
            self.assertEqual(self.previews(7, [target.name]), [])
        self.assertEqual(self.previews(7, [target.name])[0]["height"], 100)


if __name__ == "__main__":
    unittest.main()
