"""Pause tickets survive launcher restarts without reusing mutable form values."""

import tempfile
from pathlib import Path
from unittest import TestCase

import continuation as c


class PauseTicketTests(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.state = self.root / "state"
        self.job = self.state / "20261229-100000-aaaa0000"
        self.job.mkdir(parents=True)
        self.target = self.root / "my-task"
        self.target.mkdir()
        self.data = self.root / "dataset"
        self.data.mkdir()
        self.inputs = self.data / "sample.txt"
        self.inputs.write_text("teapot", encoding="utf8")
        self.config = dict(
            DATASETS=[dict(path=str(self.data))],
            WEIGHTS=str(self.root / "weights"),
            OUTPUT_DIR=str(self.root),
            RUN_NAME=self.target.name,
            STEPS=5,
            CACHE_DIR=str(self.data / "generated"),
        )
        self.req = {
            "action": "train",
            "form": {"gpu_index": "0", "steps": "5"},
            "job": "a" * 32,
        }
        c.write(self.target / "config.json", self.config)
        (self.target / "config.py").write_text("STEPS=5\n", encoding="utf8")

    def capture(self, step=1, saved=None, slider=False):
        req = dict(self.req)
        target = self.target
        if slider:
            target = self.job
            req.update(slider={"name": "style"}, confirmed=True)
            c.write(target / "slider-job.json", dict(steps=5))
        sess = c.Session(self.job, req, self.state / f"{step}.pause", saved)
        env = {}
        sess.prepare(target, env)
        self.assertTrue(Path(env["KM_PAUSE_FILE"]).is_absolute())
        if saved:
            self.assertEqual(env["KM_RESUME_FILE"], saved["checkpoint"])
        else:
            self.assertNotIn("KM_RESUME_FILE", env)
        path = (
            target
            / "checkpoints"
            / (f"{step}.safetensors" if slider else f"step_{step:08d}")
        )
        dest = path if slider else path / "state.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"snapshot")
        c.write(sess.marker, dict(step=step, steps=5, checkpoint=str(path)))
        return sess

    def saved(self, slider=False):
        s = self.capture(slider=slider)
        self.assertEqual(s.commit()["type"], "paused")
        self.assertFalse(s.marker.exists())
        return c.lookup(self.job)

    def resume(self, record):
        return c.Session(
            self.job, record["request"], self.state / "retry.pause", record
        )

    def test_restart_and_second_pause(self):
        saved = self.saved()
        self.assertEqual(len(c.list_paused(self.state)), 1)
        self.assertNotIn("job", saved["request"])
        self.resume(saved).validate()
        self.capture(3, saved).commit()
        items = c.list_paused(self.state)
        self.assertEqual([p["step"] for p in items], [3])
        self.assertNotIn("request", items[0])
        c.close_ticket(self.job, c.lookup(self.job), "completed")
        self.assertFalse(c.list_paused(self.state))
        self.assertEqual(
            c.read(self.target / c.backend.STATUS_FILE)["state"], "completed"
        )

    def test_invalid_jobs(self):
        for value in ("..", "aa", str(self.job), None, self.job.name + "/x"):
            with self.assertRaises(ValueError):
                c.job_folder(self.state, value)
        self.assertEqual(c.job_folder(self.state, self.job.name), self.job)
        d = self.saved()
        for k, v in (
            ("kind", []),
            ("step", True),
            ("gpu", "0"),
            ("updated", ""),
            ("path", None),
            ("request", {}),
        ):
            c.write(self.job / c.TICKET, dict(d, **{k: v}))
            self.assertFalse(c.list_paused(self.state))

    def test_cache_and_expanded_defaults_do_not_change_fingerprint(self):
        d = self.saved()
        cache = self.data / "generated"
        cache.mkdir()
        c.write(cache / "stats.json", {})
        c.write(self.target / "config.json", dict(self.config, RESUME=d["checkpoint"]))
        self.resume(d).validate()
        self.inputs.write_text("changed teapot", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "图集"):
            self.resume(d).validate()
        self.assertEqual(c.lookup(self.job)["step"], 1)

    def test_reject_modified_config_or_arguments(self):
        d = self.saved()
        d["request"]["form"]["steps"] = "12"
        with self.assertRaisesRegex(ValueError, "参数"):
            self.resume(d).validate()
        (self.target / "config.py").write_text("STEPS=12\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "配置"):
            self.resume(c.lookup(self.job)).validate()

    def test_missing_checkpoint_keeps_ticket(self):
        d = self.saved()
        (Path(d["checkpoint"]) / "state.json").unlink()
        with self.assertRaisesRegex(ValueError, "检查点"):
            self.resume(d).validate()
        self.assertTrue(c.list_paused(self.state))

    def test_missing_or_invalid_marker_never_looks_paused(self):
        for step in (0, 5, 6):
            with self.assertRaisesRegex(ValueError, "进度"):
                self.capture(step).commit()
        s = self.capture()
        c.write(
            s.marker,
            dict(
                step=2,
                steps=5,
                checkpoint=str(self.target / "checkpoints" / "step_00000001"),
            ),
        )
        with self.assertRaisesRegex(ValueError, "步数"):
            s.commit()
        self.assertFalse(c.list_paused(self.state))

    def test_slider_and_forget_keep_checkpoint(self):
        d = self.saved(True)
        self.resume(d).validate()
        self.assertEqual(c.list_paused(self.state)[0]["name"], "style")
        path = Path(d["checkpoint"])
        path.write_bytes(b"corrupt change")
        with self.assertRaisesRegex(ValueError, "被修改"):
            self.resume(d).validate()
        c.forget(self.job)
        self.assertFalse(c.list_paused(self.state))
        self.assertTrue(path.is_file())

    def test_cannot_jump_to_another_folder(self):
        s = self.capture()
        outside = self.root / "step_00000001"
        outside.mkdir()
        c.write(s.marker, dict(step=1, steps=5, checkpoint=str(outside)))
        with self.assertRaisesRegex(ValueError, "暂停文件"):
            s.commit()
        self.assertFalse(c.list_paused(self.state))
