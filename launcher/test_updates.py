"""Release, integrity and failure cases run in temporary workbenches without the network."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bridge
import updates

sys.path.insert(0, str(Path(__file__).parent / "src"))
import publish_update

SLUG = "example/Workbench"
NEW = "2.3.1"
COMMIT = "c" * 40


def encode(data):
    return json.dumps(data).encode("utf-8")


def meta(v):
    return encode(dict(version=v, compatibility=updates.COMPAT, repository=""))


def files(v):
    return {
        **{name: b"# fixture\n" for name in updates.MINIMUM},
        updates.VERSION_FILE: meta(v),
        "launcher/web/app.js": ("// " + v).encode(),
        "launcher/web/index.html": b"<html></html>",
        "launcher/web/updates.js": b"// fixture",
    }


class Remote:
    def __init__(self):
        self.contents = files(NEW)
        self.contents["launcher/web/new.css"] = b"body {color: teal}\n"
        self.obj = publish_update.manifest(COMMIT, self.contents, updates.CORE)
        self.asset_url = (
            f"https://github.com/{SLUG}/releases/download/kohaku-v{NEW}/{updates.ASSET}"
        )
        self.release = dict(
            tag_name="kohaku-v" + NEW, draft=False, prerelease=False, body="What's new"
        )
        self.requests = []
        self.seal()

    def seal(self):
        self.raw = encode(self.obj)
        self.release["assets"] = [
            dict(
                name=updates.ASSET,
                digest="sha256:" + updates.digest(self.raw),
                size=len(self.raw),
                state="uploaded",
                browser_download_url=self.asset_url,
            )
        ]

    def get(self, url, size):
        self.requests.append(url)
        if url == f"https://api.github.com/repos/{SLUG}/releases/latest":
            return encode(self.release)
        if url == self.asset_url:
            return self.raw
        base = f"https://raw.githubusercontent.com/{SLUG}/{COMMIT}/"
        if not url.startswith(base):
            raise AssertionError("unexpected request " + url)
        data = self.contents[url.removeprefix(base)]
        if len(data) > size:
            raise ValueError("oversized")
        return data


class UpdateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.before = files("2.3.0")
        self.before["launcher/resources.json"] = encode(dict(trainer=updates.CORE))
        self.before["runs/.kohaku2/profile.json"] = b"preserve preferences"
        self.before[".km/models.json"] = b"preserve weights"
        self.before[".venv/Scripts/python.exe"] = b"preserve env"
        for path, data in self.before.items():
            dest = self.root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        self.remote = Remote()
        self.client = updates.Updates(self.root, self.remote.get)

    def act(self, command, **kw):
        return self.client.request(dict(command=command, repository=SLUG, **kw))

    def original(self):
        for name, data in self.before.items():
            self.assertEqual((self.root / name).read_bytes(), data, name)
        self.assertFalse((self.root / "launcher/web/new.css").exists())

    def check(self):
        self.act("save")
        return self.act("check")

    def test_publisher_default_and_override_without_contact(self):
        self.assertEqual(self.client.info()["repository"], "Yukiha0309/Kohaku-Moss")
        self.assertEqual(self.client.info()["publisher"], updates.PUBLISHER)
        with self.assertRaises(ValueError):
            self.act("check")
        self.assertFalse(self.remote.requests)
        self.assertEqual(
            updates.repository("https://github.com/example/Workbench.git/"), SLUG
        )
        for text in (
            "https://github.com.evil/a/b",
            "http://github.com/a/b",
            "a/..",
            "owner/repo?foo=bar",
            "x\\y/z",
            "org/a/tree/dev",
            "org/%2e%2e",
        ):
            with self.assertRaises(ValueError, msg=text):
                updates.repository(text)
        (self.root / "launcher/update-source.json").write_bytes(
            encode(dict(repository=SLUG))
        )
        self.assertEqual(self.client.repo(), SLUG)
        self.client.request({"command": "save", "repository": ""})
        self.assertEqual(self.client.repo(), "")
        self.assertFalse(self.client.notice(updates.PUBLISHER)["available"])
        self.assertFalse(self.remote.requests)

    def test_automatic_check_does_not_download_program_or_mutate(self):
        self.act("save")
        result = self.client.notice(SLUG)
        self.assertTrue(result["available"])
        self.assertEqual(len(self.remote.requests), 2)
        self.assertFalse(self.client.pending.exists())
        self.assertFalse(self.client.backup.exists())
        self.original()

    def test_rate_limited_network_can_use_latest_release_without_a_token(self):
        report = self.check()
        self.remote.requests.clear()
        tag = "kohaku-v" + NEW
        index = publish_update.release_index(SLUG, tag, self.remote.raw, "示例更新")

        def limited(url, limit):
            if url.startswith("https://api.github.com/"):
                raise updates.ReleaseApiUnavailable()
            if (
                url
                == f"https://github.com/{SLUG}/releases/latest/download/{updates.RELEASE_INDEX}"
            ):
                return encode(index)
            return self.remote.get(url, limit)

        self.client.download = limited
        result = self.client.notice(SLUG)
        self.assertEqual(result["ticket"], report["ticket"])
        self.assertEqual(result["notes"], "示例更新")
        self.assertEqual(self.remote.requests, [self.remote.asset_url])
        self.remote.raw = b" " + self.remote.raw
        with self.assertRaisesRegex(ValueError, "校验失败"):
            self.act("install", ticket=result["ticket"])
        self.original()

    def test_latest_release_redirect_is_pinned_to_repository_and_asset(self):
        prefix = f"https://github.com/{SLUG}/releases/"
        first = updates.Request(prefix + "latest/download/" + updates.RELEASE_INDEX)
        good = prefix + "download/kohaku-v2.3.1/" + updates.RELEASE_INDEX
        redirect = updates._GitHubRedirect()
        self.assertEqual(
            redirect.redirect_request(first, None, 302, "", {}, good).full_url, good
        )
        for bad in (
            good.replace(SLUG, "other/Workbench"),
            good + ".zip",
            good.replace("github.com", "example.com"),
            good + "?bad",
        ):
            with self.assertRaises(ValueError):
                redirect.redirect_request(first, None, 302, "", {}, bad)

    def test_changed_only_install_rollback_and_redo(self):
        p = self.check()
        self.assertEqual(p["count"], 3)
        self.assertEqual(len(self.remote.requests), 2)
        messages = []
        self.client.notify = messages.append
        self.assertEqual(self.act("install", ticket=p["ticket"]), {"version": NEW})
        self.assertIn("3 / 3", messages[-2])
        self.assertIn("备份", messages[-1])
        self.assertEqual(self.client.info()["previous"], "2.3.0")
        self.assertEqual(self.client.repo(), SLUG)
        self.assertEqual(
            len([u for u in self.remote.requests if "raw.githubusercontent.com/" in u]),
            3,
        )
        for n, data in self.remote.contents.items():
            self.assertEqual((self.root / n).read_bytes(), data)
        self.assertFalse(self.act("check")["available"])
        self.act("rollback")
        self.original()
        self.assertEqual(self.act("rollback")["version"], NEW)
        self.assertEqual(self.client.local(), NEW)

    @unittest.skipUnless(os.name == "nt", "Windows offline recovery")
    def test_offline_rollback_uses_local_backup_only_with_consent(self):
        ticket = self.check()["ticket"]
        self.act("install", ticket=ticket)
        self.remote.requests.clear()
        with (
            patch.object(updates, "Updates", return_value=self.client),
            patch.object(sys, "argv", ["updates.py", "--rollback"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with patch("builtins.input", return_value="no"):
                updates.standalone()
            self.assertEqual(self.client.local(), NEW)
            with patch("builtins.input", return_value="YES"):
                updates.standalone()
        self.assertEqual(self.client.local(), "2.3.0")
        self.original()
        self.assertFalse(self.remote.requests)

    def test_version_marker_required_before_any_network_access(self):
        (self.root / updates.VERSION_FILE).unlink()
        with self.assertRaises(ValueError):
            self.client.plan(updates.PUBLISHER)
        self.assertFalse(self.remote.requests)

    def test_stale_ticket_and_damaged_file(self):
        p = self.check()
        with self.assertRaises(ValueError):
            self.act("install", ticket="not-a-ticket")
        self.remote.contents["launcher/web/new.css"] = b"broken"
        with self.assertRaises(ValueError):
            self.act("install", ticket=p["ticket"])
        self.original()
        local = self.root / "launcher/web/app.js"
        local.write_text("custom", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "已变化"):
            self.act("install", ticket=p["ticket"])
        self.assertEqual(local.read_text(), "custom")

    def test_no_cross_repo_or_untrusted_host(self):
        self.act("save")
        self.remote.release["assets"][0]["browser_download_url"] = (
            "https://elsewhere.invalid/x"
        )
        with self.assertRaises(ValueError):
            self.act("check")
        for url in (
            "https://github.com/foo",
            "https://release-assets.githubusercontent.com/abc",
        ):
            updates._check_url(url)
        for url in (
            "file:///Windows",
            "http://github.com",
            "https://github.com@evil.invalid/x",
        ):
            with self.assertRaises(ValueError):
                updates._check_url(url)
        self.assertEqual(len(self.remote.requests), 1)

    def test_tag_downgrade_or_preview(self):
        self.act("save")
        for tag in ("v4.0.0", "kohaku-v3.0.0-rc1", "kohaku-v9999999999.0.0"):
            self.remote.release.update(tag_name=tag)
            with self.assertRaises(ValueError):
                self.act("check")
        self.remote.release.update(tag_name="kohaku-v2.1.0")
        self.assertFalse(self.act("check")["available"])
        self.remote.release.update(prerelease=True)
        with self.assertRaises(ValueError):
            self.act("check")
        self.original()

    def test_unsafe_or_duplicate_name(self):
        self.act("save")
        row = self.remote.obj["files"][-1]
        for name in (
            "launcher/../runs/a.py",
            "/launcher/web/app.js",
            "launcher/web/app.js:evil",
            "launcher\\app.py",
            "launcher/runtime/file.py",
            "launcher/CON.py",
            "launcher/aux.py",
            "launcher/bin/probe.exe",
            "launcher/web/test_fake.js",
            "launcher/bridge.py",
        ):
            row["path"] = name
            self.remote.seal()
            with self.assertRaises(ValueError, msg=name):
                self.act("check")
        self.original()

    def test_corrupt_manifest_and_wrong_core(self):
        self.act("save")
        self.remote.raw += b" "
        with self.assertRaises(ValueError):
            self.act("check")
        self.remote.obj["trainer"] = "other"
        self.remote.seal()
        with self.assertRaises(ValueError):
            self.act("check")
        self.original()

    def test_syntax_error_rejected_before_swap(self):
        self.remote.contents["launcher/bridge.py"] = b"def broken()"
        for row in self.remote.obj["files"]:
            if row["path"] == "launcher/bridge.py":
                row.update(size=12, sha256=updates.digest(b"def broken()"))
        self.remote.seal()
        p = self.check()
        with self.assertRaisesRegex(ValueError, "语法"):
            self.act("install", ticket=p["ticket"])
        self.original()

    def test_replace_failure_recovers(self):
        p = self.check()
        original = updates._atomic
        fail = [True]

        def write(path, data):
            if path.name == "version.json" and fail and fail.pop():
                raise OSError("synthetic write failure")
            original(path, data)

        with (
            patch.object(updates, "_atomic", side_effect=write),
            self.assertRaises(OSError),
        ):
            self.act("install", ticket=p["ticket"])
        self.original()
        self.assertFalse(self.client.pending.exists())

    def test_crash_recovery(self):
        old = {updates.VERSION_FILE: meta("2.3.0"), "launcher/web/new.css": None}
        updates._atomic(self.client.pending, updates._snapshot(old, "2.3.0", NEW))
        updates._atomic(self.root / updates.VERSION_FILE, meta(NEW))
        updates._atomic(self.root / "launcher/web/new.css", b"new")
        self.assertTrue(self.client.info()["interrupted"])
        self.assertTrue(self.act("recover")["recovered"])
        self.original()
        self.assertFalse(self.client.pending.exists())

    @unittest.skipUnless(os.name == "nt", "Windows desktop job locking")
    def test_bridge_blocks_both_active_status_and_job_lock(self):
        import msvcrt

        state = self.root / "runs/.kohaku2"
        req = dict(action="workbenchUpdate", command="install", repository=SLUG)
        with (
            patch.object(bridge, "STATE", state),
            patch.object(bridge, "folders", return_value=[self.root]),
            patch.object(bridge, "read", return_value=dict(state="running")),
            patch.object(
                updates, "Updates", side_effect=AssertionError("must not start")
            ),
        ):
            with self.assertRaisesRegex(ValueError, "运行中"):
                bridge.main(req)
            with (state / "task.lock").open("a+b") as lock:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                with self.assertRaisesRegex(ValueError, "另一个启动器"):
                    bridge.main(req)

    def test_release_whitelist_matches_real_code(self):
        paths = publish_update.sources()
        self.assertIn("launcher/web/workbench.js", paths)
        self.assertIn("launcher/training_eta.py", paths)
        self.assertIn("launcher/desktop_gpu.py", paths)
        import desktop_gpu

        self.assertTrue(callable(desktop_gpu.manual))
        self.assertTrue(callable(desktop_gpu.memory_estimate))
        self.assertNotIn("launcher/resources.json", paths)
        files_actual = {p: (publish_update.ROOT / p).read_bytes() for p in paths}
        obj = publish_update.manifest(COMMIT, files_actual, updates.CORE)
        self.assertLess(len(encode(obj)), updates.MAX_MANIFEST)
        self.assertEqual(len(paths), len(obj["files"]))

    def test_github_build_preserves_all_packages_without_duplication(self):
        package = publish_update.package
        pkgs = {
            item["file"]: Path(item["file"])
            for item in package.CATALOG["packages"]
            if not item["v"].endswith("+cu126")
        }
        online, offline = package.split_dependencies(pkgs)
        self.assertFalse(online.keys() & offline.keys())
        self.assertEqual(online | offline, pkgs)
        self.assertEqual(len(offline), 1)
        self.assertTrue(next(iter(offline)).startswith("torch-"))
        with self.assertRaises(ValueError):
            package.split_dependencies(online)

    def test_public_snapshot_rejects_modified_or_unsafe_upstream_files(self):
        package = publish_update.package
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(package, "ROOT", Path(temp)),
        ):
            index = Path(temp) / "launcher/upstream-files.json"
            index.parent.mkdir()
            original = Path(temp) / "UPSTREAM.md"
            original.write_bytes(b"pinned")
            snap = dict(
                trainer=updates.CORE, files={"README.md": updates.digest(b"pinned")}
            )
            index.write_bytes(encode(snap))
            self.assertEqual(dict(package.upstream_files()), {"README.md": b"pinned"})
            original.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                dict(package.upstream_files())
            for path in [
                "src/../runs/log.txt",
                "launcher/update-source.json",
                "src/C:private.py",
            ]:
                snap["files"] = {path: updates.digest(b"pinned")}
                index.write_bytes(encode(snap))
                with self.assertRaises(ValueError):
                    dict(package.upstream_files())

    def test_publisher_refuses_personal_files(self):
        publish_update.check_private(publish_update.sources())
        for path in (
            "runs/test.txt",
            "frontend/desktop_appearance.json",
            "frontend/desktop_output.log",
            ".km/models.json",
            "models/diffusion.safetensors",
            "frontend/desktop_app.py.bak_1",
        ):
            with self.assertRaisesRegex(ValueError, "本机数据"):
                publish_update.check_private([path])

    @unittest.skipUnless(shutil.which("git"), "Git is needed for the publisher test")
    def test_publisher_reads_committed_bytes_in_disposable_repo(self):
        # Use a separate synthetic repository without touching the user's index,
        # remotes, Git hooks, author settings or history.
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            src = work / "launcher/src"
            src.mkdir(parents=True)
            data = files(NEW)
            data["launcher/resources.json"] = encode(dict(trainer=updates.CORE))
            data["launcher/src/publish_update.py"] = b"# fake publisher\n"
            data["launcher/src/package.py"] = b"# fake package list\n"
            for name, value in data.items():
                target = work / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(value)

            def local_git(*args):
                result = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(work),
                        "-c",
                        "user.name=Test",
                        "-c",
                        "user.email=local@example.invalid",
                        "-c",
                        "core.hooksPath=" + str(work / "no-hooks"),
                        "-c",
                        "commit.gpgSign=false",
                        *args,
                    ],
                    capture_output=True,
                    env=os.environ.copy(),
                )
                self.assertEqual(
                    result.returncode, 0, result.stderr.decode("utf-8", "replace")
                )

            local_git("init", "-q")
            local_git("config", "core.autocrlf", "false")
            local_git("add", "--", "launcher")
            local_git("commit", "-qm", "synthetic fixture")
            with (
                patch.object(publish_update, "ROOT", work),
                patch.object(
                    publish_update, "sources", return_value=sorted(updates.MINIMUM)
                ),
            ):
                obj = publish_update.committed_manifest()
                self.assertEqual(obj["version"], NEW)
                self.assertEqual(len(obj["commit"]), 40)
                for row in obj["files"]:
                    self.assertEqual(row["sha256"], updates.digest(data[row["path"]]))
                (work / "launcher/web/app.js").write_bytes(b"new uncommitted content")
                with self.assertRaisesRegex(ValueError, "未提交"):
                    publish_update.committed_manifest()


if __name__ == "__main__":
    unittest.main()
