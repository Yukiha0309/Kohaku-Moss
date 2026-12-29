"""Exercise the legacy viewer without running training or touching user files."""

import json
import stat
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bridge
import run_watch
from PIL import Image


class WatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name).resolve() / "旧版 样例"
        self.run.mkdir()
        self.path = str(self.run)
        self.metrics = self.run / "metrics.jsonl"
        self.status = self.run / "desktop_status.json"
        self.log = self.run / "desktop_training.log"
        self.write("config.json", STEPS=1220, SAMPLE_EVERY=300, SAMPLE_PROMPTS=["hidden"])
        self.write("desktop_status.json", state="running", stage="train", pid=4321,
                   control_token="private-control")
        self.log.write_text("step 804\n", encoding="utf8")
        self.metrics.write_text(
            '{"step":800,"step_time":2,"loss":0.3}\n'
            '{"step":804,"step_time":1.5,"loss":0.2,"lr":0.0001,"control_token":12345}\n',
            encoding="utf8",
        )

    def write(self, filename, **data):
        (self.run / filename).write_text(json.dumps(data), encoding="utf8")

    def files(self):
        return {
            str(p.relative_to(self.run)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in self.run.rglob("*") if p.is_file()
        }

    def test_read_only_no_registration_no_execution(self):
        (self.run / "config.py").write_text("raise RuntimeError('not executable')")
        before = self.files()
        with patch.object(bridge, "STATE", self.run / "do-not-create"):
            data = bridge.main(dict(action="watchRun", path=self.path))
        self.assertEqual(before, self.files())
        self.assertTrue(data["external"] and data["follow"])
        self.assertEqual(data["step"], 804)
        self.assertEqual(data["last"]["lr"], 0.0001)
        self.assertEqual(data["eta"]["remaining"], (1220 - 804) * 1.5)
        self.assertEqual(data["guide"]["sampling"]["prompts"], 1)
        self.assertEqual(data["log"].splitlines(), ["step 804"])
        for value in ("private-control", "control_token", "pid", "hidden", "config.py"):
            self.assertNotIn(value, json.dumps(data, allow_nan=False))

    def test_in_progress_partial_writes_and_finish(self):
        with self.metrics.open("a", encoding="utf8") as f:
            f.write('bad\n{"step":814,"loss":')
            f.flush()
            self.assertEqual(run_watch.snapshot(self.path)["step"], 804)
            f.write('0.19,"step_time":1.6}\n')
            f.flush()
            self.assertEqual(run_watch.snapshot(self.path)["step"], 814)
        self.status.write_text('{"state":')
        with self.assertRaisesRegex(ValueError, "desktop_status"):
            run_watch.snapshot(self.path)
        for state in ("failed", "completed", "cancelled", "paused"):
            self.write("desktop_status.json", state=state)
            record = run_watch.snapshot(self.path)
            self.assertEqual(record["state"], state)
            self.assertFalse(record["follow"])
            self.assertIsNone(record["eta"])

    def test_stale_no_guessing_live_or_completed(self):
        r = run_watch.snapshot(self.path, now=time.time() + 300)
        self.assertTrue(r["stale"] and r["follow"])
        self.assertIsNone(r["eta"])
        self.status.unlink()
        r = run_watch.snapshot(self.path)
        self.assertEqual(r["state"], "unknown")
        self.assertTrue(r["follow"])
        self.assertIsNone(r["eta"])

    def test_before_first_metric(self):
        self.metrics.unlink()
        self.write("desktop_status.json", state="running", stage="cache_latents")
        r = run_watch.snapshot(self.path)
        self.assertEqual((r["step"], r["stage"]), (0, "cache_latents"))
        self.assertTrue(r["follow"])
        self.assertIsNone(r["eta"])

    def test_tail_bounded_and_json_safe(self):
        self.metrics.write_text(
            "x" * 2100000 + "\n" +
            "".join('{"step":%d,"loss":0.1}\n' % i for i in range(1, 805)) +
            '{"step":805,"vram_device":11,"loss":NaN,"lr":Infinity}\n'
        )
        self.log.write_text("A" * 100000)
        r = run_watch.snapshot(self.path)
        self.assertEqual(len(r["curve"]), 800)
        self.assertEqual(r["step"], 805)
        self.assertEqual(r["devicePeak"], 11)
        self.assertNotIn("loss", r["last"])
        self.assertLessEqual(len(r["log"]), 10000)
        json.dumps(r, allow_nan=False)

    def test_requires_selected_local_run(self):
        for value in (None, "", ".", "../", str(self.run.parent), r"\\server\share\demo"):
            with self.assertRaises(ValueError):
                run_watch.snapshot(value)
        for total in ("200", 0, -1, True):
            self.write("config.json", STEPS=total)
            with self.assertRaises(ValueError):
                run_watch.snapshot(self.path)
        self.write("config.json", STEPS=1000)
        self.status.unlink()
        self.metrics.unlink()
        with self.assertRaises(ValueError):
            run_watch.snapshot(self.path)

    def test_link_and_reparse_attributes_rejected(self):
        # Windows can forbid creating real symlinks for non-admin test accounts.
        for mode, attributes in ((stat.S_IFLNK, 0), (stat.S_IFREG, stat.FILE_ATTRIBUTE_REPARSE_POINT)):
            meta = SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
            with patch.object(Path, "lstat", return_value=meta), self.assertRaises(ValueError):
                run_watch._file(self.log)

    def test_preview_without_registering_as_training_history(self):
        samples = self.run / "samples" / "step_00000600"
        samples.mkdir(parents=True)
        with Image.new("RGB", (32, 48), "blue") as picture:
            picture.save(samples / "000.png")
        before = self.files()
        self.assertTrue(run_watch.snapshot(self.path)["guide"]["stamp"])
        with patch.object(bridge, "folders", return_value=[]), patch.object(
            bridge, "STATE", self.run.parent / "test-ui"
        ):
            req = dict(action="sampleIndex", path=self.path, watch=True)
            self.assertEqual(bridge.main(req)["count"], 1)
            thumbs = bridge.main(dict(req, action="sampleImages", step=600, names=["000.png"]))
            self.assertTrue(thumbs["images"][0]["src"].startswith("data:image/jpeg;base64,"))
            for action in ("detail", "sampleIndex"):
                with self.assertRaises(ValueError):
                    bridge.main(dict(req, action=action, watch=action == "detail"))
        self.assertEqual(before, self.files())


if __name__ == "__main__":
    unittest.main()
