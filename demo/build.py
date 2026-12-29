"""Build a small, reproducible, reversible add-on using the published 2.3.0 Windows ZIP."""

from pathlib import Path
import argparse
import hashlib
import json
import zipfile
import switch
from switch import BASE, VERSION, FILES, digest

ROOT = Path(__file__).resolve().parents[1]
STABLE_SHA256 = "233fec53417d262b6b65012fc01f06c40fa255ddea9685df186a04206852ae09"
NAME = f"Kohaku-Pair-Demo-{VERSION}"
ASSET = f"{NAME}-for-2.3.0-Windows-x64.zip"


def cmd(mode):
    script = r"""@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PY=..\launcher\runtime\python\python.exe"
if not exist "%PY%" set "PY=..\..\launcher\runtime\python\python.exe"
if not exist "%PY%" goto missing
"%PY%" -I -S -B -X utf8 "payload\switch.py" @MODE@
set "RESULT=%ERRORLEVEL%"
goto done
:missing
echo 请先解压，关闭琥珀炉，再把整个 Kohaku-Pair-Demo-0.1.0 文件夹放到琥珀炉.exe 旁边。
set "RESULT=1"
:done
popd
pause
exit /b %RESULT%
"""
    return script.replace("@MODE@", mode).replace("\n", "\r\n").encode("utf8")


def build(stable, out):
    with stable.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != STABLE_SHA256:
            raise ValueError("Use the unmodified 2.3.0 Windows main ZIP.")
    entries = {}
    manifest = {"stable": {}, "demo": {}}
    with zipfile.ZipFile(stable) as z:
        for n in FILES:
            if n != FILES[0]:
                stable_data = z.read(f"Kohaku-Moss-{BASE}/" + n)
                manifest["stable"][n] = digest(stable_data)
                entries["payload/stable/" + n] = stable_data
            data = (ROOT / n).read_bytes().replace(b"\r\n", b"\n")
            if not data or (n.endswith(".py") and not compile(data, n, "exec")):
                raise ValueError(n)
            entries["payload/demo/" + n] = data
            manifest["demo"][n] = digest(data)
    index = json.dumps(manifest, sort_keys=True, indent=2).encode("utf8")
    entries["payload/files.json"] = index
    code = (
        Path(switch.__file__).read_text("utf8").replace("@MANIFEST_SHA@", digest(index))
    )
    compile(code, "switch.py", "exec")
    entries["payload/switch.py"] = code.encode("utf8")
    entries["1-启用 Demo.cmd"] = cmd("install")
    entries["2-移除 Demo.cmd"] = cmd("remove")
    entries["LICENSE.txt"] = (ROOT / "LICENSE").read_bytes()
    entries["使用说明.md"] = (ROOT / "demo/README.md").read_bytes()
    entries["先读我.txt"] = (
        (ROOT / "demo/START.txt")
        .read_text("utf-8-sig")
        .replace("\n", "\r\n")
        .encode("utf-8-sig")
    )
    entries["NOTICE.txt"] = (
        "Kohaku Pair Demo 0.1.0 for Kohaku Moss 2.3.0\n"
        "Training core by KohakuBlueleaf and contributors. See LICENSE.txt.\n"
        "Community desktop changes by Yukiha0309 with AI-assisted development.\n"
        "Includes the original 2.3.0 workbench files for offline restoration, and modified "
        "core.py, bridge.py, web/app.js and web/workbench.js plus the experimental kohaku_pair.py optimizer.\n"
        "https://github.com/Yukiha0309/Kohaku-Moss/releases/tag/kohaku-pair-demo-v0.1.0\n"
    ).encode("utf8")
    for n, data in entries.items():
        text = data.decode("utf-8-sig").lower().replace("\\", "/")
        if any(
            p in text
            for p in (
                ROOT.as_posix().lower(),
                Path.home().as_posix().lower(),
                "h:/ai/",
                "c:/users/",
                "github_pat_",
                "ghp_",
            )
        ):
            raise ValueError("Local data in " + n)
    out.mkdir(parents=True, exist_ok=True)
    artifact = out / ASSET
    with zipfile.ZipFile(artifact, "w") as z:
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo(NAME + "/" + name, date_time=(2026, 12, 29, 0, 0, 0))
            info.create_system = 0
            info.external_attr = 32
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(artifact) as z:
        if (
            z.testzip()
            or len(z.namelist()) != len(entries)
            or any(z.read(NAME + "/" + n) != v for n, v in entries.items())
        ):
            raise ValueError("ZIP verification failed")
    checksum = digest(artifact.read_bytes()) + "  " + ASSET + "\n"
    (out / "SHA256SUMS.txt").write_text(checksum, encoding="ascii", newline="\n")
    print(artifact.stat().st_size, "bytes", checksum)
    return artifact


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stable", type=Path, help="Original Kohaku-Moss-2.3.0-Windows-x64.zip"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "dist" / "pair-demo-0.1.0")
    opts = ap.parse_args()
    build(opts.stable, opts.out)
