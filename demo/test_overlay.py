"""Offline Windows integration tests using an untouched 2.3.0 main ZIP and the release ZIP."""

import argparse
import hashlib
import msvcrt
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile
from switch import FILES, BASE
from build import NAME, STABLE_SHA256


def test(stable, artifact):
    with stable.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == STABLE_SHA256
    with tempfile.TemporaryDirectory(prefix="Kohaku Demo 测试 ") as tmp:
        p = Path(tmp)
        with zipfile.ZipFile(stable) as z:
            z.extractall(p)
        root = p / ("Kohaku-Moss-" + BASE)
        before = {
            n: (root / n).read_bytes() if (root / n).exists() else None for n in FILES
        }
        marker = root / "launcher/version.json"
        version = marker.read_bytes()
        lock = root / "runs/.kohaku2/task.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        sentinel = lock.parent / "profile.json"
        sentinel.write_bytes(b'{"form":{"optimizer":"muon"}}')
        data = root / "runs" / "private" / "my-model.safetensors"
        data.parent.mkdir(parents=True)
        data.write_bytes(b"not a model")
        with zipfile.ZipFile(artifact) as z:
            assert not z.testzip() and len(set(z.namelist())) == len(z.namelist())
            assert all(
                i.startswith(NAME + "/") and ".." not in Path(i).parts
                for i in z.namelist()
            )
            z.extractall(root)
        folder = root / NAME
        exe = root / "launcher/runtime/python/python.exe"

        def get():
            return {
                n: (root / n).read_bytes() if (root / n).exists() else None
                for n in FILES
            }

        def invoke(mode, expect=0):
            cmd = [
                "cmd.exe",
                "/d",
                "/c",
                "call",
                ("1-启用 Demo.cmd" if mode == "install" else "2-移除 Demo.cmd"),
            ]
            r = subprocess.run(
                cmd,
                cwd=folder,
                input=b"\r\n",
                capture_output=True,
                timeout=60,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            assert r.returncode == expect, (
                mode,
                r.returncode,
                r.stdout.decode("utf8", "replace")[-300:],
                r.stderr.decode("utf8", "replace")[-300:],
            )
            assert (
                data.read_bytes() == b"not a model"
                and sentinel.read_bytes() == b'{"form":{"optimizer":"muon"}}'
            )

        def inspect(status):
            r = subprocess.run(
                [
                    exe,
                    "-I",
                    "-S",
                    "-B",
                    "-X",
                    "utf8",
                    folder / "payload/switch.py",
                    "check",
                ],
                cwd=root,
                check=True,
                capture_output=True,
                timeout=30,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            assert r.stdout.decode("utf8").strip().endswith(status)

        inspect("stable")
        with lock.open("a+b") as file:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                invoke("install", 1)
            finally:
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        assert get() == before
        marker.write_bytes(version.replace(b"2.3.0", b"2.3.1"))
        invoke("install", 1)
        marker.write_bytes(version)
        assert get() == before
        pending = root / ".km/workbench/pending.json"
        pending.parent.mkdir(parents=True, exist_ok=True)
        pending.write_bytes(b"{}")
        invoke("install", 1)
        assert get() == before
        pending.unlink()
        changed = root / FILES[2]
        changed.write_bytes(b"# user-edited")
        invoke("install", 1)
        assert changed.read_bytes() == b"# user-edited"
        changed.write_bytes(before[FILES[2]])
        assert get() == before
        add = folder / "payload/demo" / FILES[0]
        good = add.read_bytes()
        add.write_bytes(good + b"# damaged")
        invoke("install", 1)
        assert get() == before
        add.write_bytes(good)
        invoke("install")
        after = get()
        assert all(
            after[n] == (folder / "payload/demo" / n).read_bytes() for n in FILES
        )
        assert marker.read_bytes() == version
        inspect("demo")
        invoke("install")
        assert get() == after
        changed.write_bytes(b"# later change")
        invoke("remove", 1)
        assert changed.read_bytes() == b"# later change"
        changed.write_bytes(after[FILES[2]])
        invoke("remove")
        inspect("stable")
        assert get() == before
        invoke("remove")
        assert get() == before
        # Simulate interrupted activation. All files are known versions.
        (root / FILES[0]).write_bytes(good)
        inspect("partial")
        invoke("install")
        assert get() == after
        invoke("remove")
        assert get() == before
        nested = root / "解压后 (1)" / NAME
        nested.parent.mkdir()
        shutil.copytree(folder, nested)
        folder = nested
        invoke("install")
        assert get() == after
        invoke("remove")
        assert get() == before and marker.read_bytes() == version
        print(
            "Pass: offline install, remove, idempotency, version, lock, recovery, changed files, corruption, nested paths and user data"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stable", type=Path)
    ap.add_argument("archive", type=Path)
    args = ap.parse_args()
    test(args.stable, args.archive)
