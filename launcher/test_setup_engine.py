"""Offline contract tests for the embedded bootstrap worker."""

import hashlib
import io
import json
import tempfile
from pathlib import Path
from unittest import TestCase, mock
from urllib.parse import urlsplit

import setup_engine as s


class InstallerTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        with_vars = mock.patch.multiple(
            s,
            ROOT=root,
            RUNTIME=root / "runtime",
            PRIVATE=root / ".km",
            STATE=root / "state",
            driver=lambda: (13000, [89]),
            compiler_status=lambda: {},
            send=lambda **_: None,
        )
        with_vars.start()
        self.addCleanup(with_vars.stop)
        self.req = dict(action="setup", job="d" * 32)
        self.base = root / "models"

    def test_read_only_run_on_original_230_and_new_host(self):
        root = self.base / "旧窗口"
        root.mkdir(parents=True)
        (root / "config.json").write_text('{"STEPS":1000}')
        (root / "desktop_status.json").write_text('{"state":"running","stage":"train"}')
        (root / "metrics.jsonl").write_text('{"step":32,"loss":0.2}')
        for req in (
            dict(action="setupInspect", inspect="trainingRun"),
            dict(action="watchRun"),
        ):
            req["path"] = str(root)
            data = io.BytesIO(json.dumps(req).encode())
            with mock.patch.object(s.sys, "stdin", buffer=data), mock.patch.object(
                s, "send"
            ) as sent, mock.patch.object(s, "Installer") as installer:
                self.assertEqual(s.main(), 0)
            result = sent.call_args.kwargs["result"]
            self.assertTrue(result["external"] and result["follow"])
            self.assertEqual(result["step"], 32)
            installer.assert_not_called()
            self.assertFalse(s.STATE.exists())

    def test_catalog(self):
        for tag in ("cu126", "cu130"):
            items = s.lock_items(tag)
            self.assertEqual(len(items), 71)
            self.assertEqual(len(set(x["name"] for x in items)), len(items))
            for name in ("torch", "torchvision"):
                self.assertTrue(
                    next(x["v"] for x in items if x["name"] == name).endswith("+" + tag)
                )
        for item in [
            *s.CATALOG["packages"],
            *s.CATALOG["models"].values(),
            *s.CATALOG["nvcc"].values(),
        ]:
            self.assertEqual(urlsplit(item["url"]).scheme, "https")
            self.assertRegex(item["sha256"], r"^[a-f0-9]{64}$")
            self.assertGreater(item["size"], 0)
            self.assertNotIn("..", Path(item.get("file", "")).parts)

    def test_select(self):
        self.assertEqual(s.select_cuda(13000, [89])[:2], ("cu130", True))
        self.assertEqual(s.select_cuda(12060, [89])[:2], ("cu126", True))
        self.assertEqual(s.select_cuda(13000, [70])[:2], ("cu126", True))
        for driver, cards in (
            (13000, []),
            (13000, [60]),
            (12060, [120]),
            (11000, [86]),
        ):
            self.assertFalse(s.select_cuda(driver, cards)[1])

    def test_inspection_never_installs(self):
        for selection in s.MODELS:
            data = s.Installer(dict(action="setupInspect", model=selection)).execute()
            self.assertEqual(data["path"], str(self.base))
            self.assertEqual(len(data["components"]), 3)
            self.assertEqual(
                data["modelBytes"], sum(x["size"] for x in data["components"])
            )
            self.assertFalse(data["runtime"]["ready"])
        self.assertFalse(any(s.ROOT.iterdir()))

    def test_old_vae_name(self):
        cat = s.CATALOG["models"]
        small = "vae/flux2-vae_small.safetensors"
        full = "vae/flux2-vae.safetensors"
        path = self.base / small
        path.parent.mkdir(parents=True)
        with mock.patch.dict(cat, {full: dict(cat[full], size=4)}):
            path.write_bytes(b"full")
            rec = s.model_files(self.base, "base-int8")[-1]
            self.assertEqual(rec["sha256"], cat[full]["sha256"])
            self.assertEqual(rec["status"], "ready")

    def test_inputs(self):
        for data in (
            {"path": "../outside"},
            {"path": str(self.base.anchor)},
            {"model": "bogus"},
            {"mirror": "http://untrusted.invalid"},
            {"action": "other"},
            {"job": ".."},
            {"task": "evil"},
        ):
            with self.assertRaises(ValueError):
                s.Installer({**self.req, **data}).execute()

    def test_model_conflict_preserved(self):
        runner = s.Installer(dict(self.req, task="models"))
        p = self.base / runner.models[0]["file"]
        p.parent.mkdir(parents=True)
        p.write_bytes(b"user file")
        with self.assertRaisesRegex(ValueError, "已保留"):
            s.Installer(runner.req).execute()
        self.assertEqual(p.read_bytes(), b"user file")
        self.assertFalse((s.PRIVATE / "models.json").exists())

    def test_model_success_and_existing_path(self):
        data = b"model"
        expected = hashlib.sha256(data).hexdigest()
        runner = s.Installer(
            dict(
                self.req, task="models", model="sft-bf16", path=str(self.base / "选择")
            )
        )
        for entry in runner.models:
            entry.update(size=len(data), sha256=expected)
            p = runner.base / entry["file"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        self.assertTrue(runner.execute()["ok"])
        self.assertEqual(s.weights_root(""), runner.base)
        self.assertEqual(
            json.loads((s.PRIVATE / "models.json").read_bytes())["model"], "sft-bf16"
        )

    def test_ignored_invalid_pointer(self):
        s.publish(s.PRIVATE / "current.txt", "../elsewhere")
        self.assertEqual(s.runtime_home(), s.ROOT / ".venv")
        d = s.PRIVATE / "env-cu130-0a0b0c0d0e"
        d.mkdir()
        s.publish(s.PRIVATE / "current.txt", d.name)
        self.assertEqual(s.runtime_home(), d)
        self.assertFalse(s.present(d))

    def test_interrupted_install_keeps_selected_environment(self):
        old = s.PRIVATE / "env-cu130-0123456789"
        old.mkdir(parents=True)
        s.publish(s.PRIVATE / "current.txt", old.name)
        runner = s.Installer(dict(self.req, task="environment"))
        s.RUNTIME.mkdir()
        (s.RUNTIME / "uv.exe").write_bytes(b"fake")
        with (
            mock.patch.object(runner, "process_files"),
            mock.patch.object(s, "drive_free", return_value=32 * s.GIB),
            mock.patch.object(s.downloads, "verify", return_value=True),
            mock.patch.object(runner, "run", side_effect=RuntimeError("interrupted")),
        ):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                runner.execute()
        self.assertEqual(s.runtime_home(), old)
        self.assertEqual(list(s.PRIVATE.glob("env-*")), [old])

    def test_cancelled_does_not_download(self):
        runner = s.Installer(dict(self.req, task="all"))
        s.STATE.mkdir()
        runner.flag.touch()
        with mock.patch.object(s.downloads, "ensure") as ensure:
            with self.assertRaisesRegex(RuntimeError, "取消"):
                runner.execute()
        ensure.assert_not_called()

    def test_mirror_fallback(self):
        models = next(iter(s.CATALOG["models"].values()))
        self.assertIn("hf-mirror.com", s.sources(models, "mirror")[0])
        self.assertEqual(s.sources(models, "official"), [models["url"]])
        self.assertEqual(len(s.sources(models, "auto")), 2)
        official = next(iter(s.CATALOG["nvcc"].values()))
        self.assertEqual(s.sources(official, "mirror"), [official["url"]])
