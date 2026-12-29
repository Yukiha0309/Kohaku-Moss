"""Produce shareable Windows builds from an explicit allowlist. Never walk runs or user settings."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "dist"
COMMON = (
    "launcher/resources.json",
    "launcher/version.json",
    "launcher/web/workbench.css",
    "launcher/web/workbench.js",
    "launcher/web/updates.js",
    "launcher/web/setup.js",
    "launcher/web/setup.css",
    "launcher/web/guidance.css",
    "launcher/web/guidance.js",
    "launcher/web/gallery.js",
    "launcher/runtime/uv.exe",
    "launcher/runtime/LICENSE-APACHE",
    "launcher/runtime/LICENSE-MIT",
    "launcher/src/quant_rows.cu",
    "launcher/bin/Microsoft.Web.WebView2.Core.dll",
    "launcher/bin/Microsoft.Web.WebView2.WinForms.dll",
    "launcher/bin/WebView2Loader.dll",
    "launcher/bin/LICENSE.txt",
    "launcher/bin/NOTICE.txt",
    "launcher/bin/probe.exe",
    "launcher/bin/bench.fatbin",
    "launcher/web/index.html",
    "launcher/web/style.css",
    "launcher/web/app.js",
    "launcher/web/labs.js",
    "launcher/web/labs.css",
    "launcher/web/slider.js",
    "launcher/web/slider.css",
    "launcher/web/landscape.js",
)
BACKEND = (
    "updates",
    "desktop_gpu",
    "training_eta",
    "run_watch",
    "guidance",
    "exposure",
    "sample_gallery",
    "setup_engine",
    "downloads",
    "continuation",
    "formal_pause",
    "slider_pause",
    "slider",
    "slider_train",
    "core",
    "cache_ops",
    "bridge",
    "dataset_lab",
    "layer_plan",
    "precision_lab",
    "adaptive",
    "calibrate",
    "cuda_rows",
    "backward_engine",
    "backward_mm",
    "backward_attn",
    "engine_plus",
    "feedback_lr",
    "attention_reuse",
    "live_memory",
    "forward_mm",
    "fused_update",
    "token_packing",
    "mixed_precision",
    "precision_stream",
    "quant_residual",
    "residual_cuda",
    "selective_blocks",
    "transfer_budget",
    "adapter_fusion",
    "adapter_cuda",
)
COMPAT = (
    "desktop_backend",
    "desktop_presets",
    "desktop_sample_config",
    "desktop_process",
)


APP = (
    "Kohaku-Moss-"
    + json.loads((ROOT / "launcher/version.json").read_bytes())["version"]
)
EXE = "琥珀炉.exe"
CATALOG = json.loads((ROOT / "launcher/resources.json").read_bytes())
UPSTREAM = (
    "src",
    "scripts",
    "configs",
    "examples",
    "docs",
    "LICENSE",
    "pyproject.toml",
    "setup.py",
    "MANIFEST.in",
    "README.md",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def upstream_files():
    # A source snapshot has its own Git history. Its pinned, reviewed allowlist
    # stays usable in a GitHub source ZIP without fetching a second repository.
    tree = CATALOG["trainer"]
    index = ROOT / "launcher/upstream-files.json"
    if index.is_file():
        snapshot = json.loads(index.read_bytes())
        if snapshot["trainer"] != tree or not isinstance(snapshot["files"], dict):
            raise ValueError("Unexpected trainer snapshot")
        names = snapshot["files"]
    else:
        git = ["git", "-C", str(ROOT)]
        subprocess.run([*git, "diff", "--quiet", tree, "--", *UPSTREAM], check=True)
        paths = subprocess.check_output(
            [*git, "ls-tree", "-rz", "--name-only", tree, "--", *UPSTREAM]
        )
        names = dict.fromkeys(paths.decode("utf8").rstrip("\0").split("\0"))
    for name, expected in names.items():
        if name.startswith("configs/user/"):
            continue
        if (
            not name
            or name.split("/")[0] not in UPSTREAM
            or any(p in ("", ".", "..") for p in name.split("/"))
            or "\\" in name
            or ":" in name
        ):
            raise ValueError(f"Invalid upstream path {name}")
        path = ROOT / (
            "UPSTREAM.md" if index.is_file() and name == "README.md" else name
        )
        if path.resolve() != path.absolute() or path.suffix.lower() in {
            ".safetensors",
            ".pt",
            ".ckpt",
            ".pkl",
        }:
            raise ValueError(f"Unexpected upstream file {name}")
        data = path.read_bytes()
        if index.is_file() and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(
                f"Upstream source does not match the pinned snapshot: {name}"
            )
        yield name, data


def collect():
    files = {name: (ROOT / name).read_bytes() for name in COMMON}
    files[EXE + ".config"] = (ROOT / "launcher/src/WebView.config").read_bytes()
    # The distribution follows updates.PUBLISHER, never the builder's personal settings.
    files["使用说明.md"] = (ROOT / "launcher/README.md").read_bytes()
    files["更新说明.md"] = (ROOT / "launcher/更新说明.md").read_bytes()
    files["优化器实测.md"] = (ROOT / "launcher/优化器实测.md").read_bytes()
    files["先读我.txt"] = (
        (ROOT / "launcher/快速开始.txt")
        .read_text(encoding="utf-8-sig")
        .replace("\n", "\r\n")
        .encode("utf-8-sig")
    )
    for name in BACKEND:
        files[f"launcher/{name}.py"] = (ROOT / f"launcher/{name}.py").read_bytes()
    for name in COMPAT:
        files[f"launcher/{name}.py"] = (ROOT / f"frontend/{name}.py").read_bytes()
    if (
        hashlib.sha256(files["launcher/runtime/uv.exe"]).hexdigest()
        != CATALOG["uvHash"]
    ):
        raise ValueError("Corrupt uv.exe")
    for name, data in files.items():
        if not data:
            raise ValueError(f"Empty file {name}")
        if name.endswith((".py", ".js", ".css", ".html", ".json", ".md", ".cu")):
            # Ship the same LF bytes used by the GitHub updater on all platforms.
            data = files[name] = data.replace(b"\r\n", b"\n")
        if name.endswith(".py"):
            compile(data, name, "exec")
        if name.endswith((".js", ".html", ".md", ".css", ".py", ".txt", ".json")):
            value = data.decode("utf-8-sig").lower().replace("\\", "/")
            if any(
                path in value
                for path in (ROOT.as_posix().lower(), Path.home().as_posix().lower())
            ):
                raise ValueError(f"Local path in {name}")
    files.update(upstream_files())
    runtime = ROOT / "launcher/runtime/python"
    for path in sorted(runtime.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(runtime)
        if (
            "__pycache__" in rel.parts
            or "site-packages" in rel.parts
            or rel.parts[0] == "Scripts"
            or path.suffix in (".pyc", ".pyo")
        ):
            continue
        if path.resolve() != path.absolute():
            raise ValueError(f"Unexpected link {path}")
        files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for name in (
        "launcher/runtime/python/python.exe",
        "scripts/train/moss.py",
        "src/kohakumoss/__init__.py",
        "LICENSE",
    ):
        if name not in files:
            raise ValueError(f"Missing core file {name}")
    return files


def prepare(folder, qa=False):
    files = collect()
    print(f"Collecting {len(files)} recovery files", flush=True)
    recovery = folder / "recovery.zip"
    with ZipFile(recovery, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        rows = []
        for n, data in files.items():
            z.writestr(n, data)
            rows.append(hashlib.sha256(data).hexdigest() + "  " + n + "\n")
        z.writestr("hashes.txt", "".join(rows))
    for mode in (["-QA"], []) if qa else ([],):
        subprocess.run(
            [
                "pwsh",
                "-NoProfile",
                "-File",
                str(ROOT / "launcher/src/build.ps1"),
                "-Recovery",
                str(recovery),
                "-OutputDir",
                str(folder),
                *mode,
            ],
            check=True,
        )
    files[EXE] = (folder / EXE).read_bytes()
    if "KM_QA".encode("utf-16-le") in files[EXE]:
        raise ValueError("QA code in release")
    return files


def wheels():
    for entry in CATALOG["packages"]:
        if entry["v"].endswith("+cu126"):
            continue
        name = "launcher/runtime/wheels/" + entry["file"]
        src = ROOT / name
        if src.stat().st_size != entry["size"] or digest(src) != entry["sha256"]:
            raise ValueError(f"Corrupt dependency {name}")
        yield name, src


def release_archive(folder, name, files, packages, *, github=False):
    archive = folder / f"{APP}-{name}.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for key, data in files.items():
            z.writestr(
                f"{APP}/{key}",
                data,
                compress_type=ZIP_STORED if key == EXE else ZIP_DEFLATED,
            )
        for key, path in packages.items():
            z.write(path, f"{APP}/{key}", compress_type=ZIP_STORED)
    expected = {f"{APP}/{n}" for n in (*files, *packages)}
    with ZipFile(archive) as z:
        if (
            z.testzip() is not None
            or len(z.namelist()) != len(expected)
            or set(z.namelist()) != expected
        ):
            raise ValueError("Invalid archive")
    if github and archive.stat().st_size >= 2**31:
        raise ValueError(f"GitHub release asset too large: {archive.name}")
    sha = digest(archive)
    checksum = archive.with_suffix(".zip.sha256")
    checksum.write_text(f"{sha}  {archive.name}\n", encoding="ascii", newline="\n")
    print(archive.name, len(expected), archive.stat().st_size, "bytes", sha, flush=True)
    os.replace(archive, DIST / archive.name)
    os.replace(checksum, DIST / checksum.name)


def split_dependencies(packages):
    # Both ZIPs extract into the same versioned folder. The online archive
    # starts on its own and the installer fetches the wheel only if missing.
    offline = {
        n: p
        for n, p in packages.items()
        if p.name.startswith("torch-") and "+cu130-" in p.name
    }
    if len(offline) != 1:
        raise ValueError("Expected a single CUDA 13.0 PyTorch wheel")
    return {n: p for n, p in packages.items() if n not in offline}, offline


def build(stage=None, github=False, addon=False):
    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST, prefix="workbench-build-") as tmp:
        folder = Path(tmp)
        packages = dict(wheels())
        if addon:
            _, offline = split_dependencies(packages)
            release_archive(
                folder, "Offline-PyTorch-cu130-x64", {}, offline, github=True
            )
            return
        files = prepare(folder, qa=stage is not None)
        if stage is not None:
            # A fresh, non-distributable integration test directory. Never overlay a live install.
            stage.mkdir(parents=True, exist_ok=False)
            import shutil

            for name, data in files.items():
                dest = stage / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(data)
            (stage / "launcher/runtime/wheels").mkdir()
            for name, path in packages.items():
                shutil.copyfile(path, stage / name)
            shutil.copyfile(folder / "KohakuTest.exe", stage / "KohakuTest.exe")
            shutil.copyfile(folder / "KohakuTest.exe.config", stage / "KohakuTest.exe.config")
            print("Test area", stage, flush=True)
            return
        release_archive(folder, "Complete-Windows-x64", files, packages)
        if github:
            online, offline = split_dependencies(packages)
            release_archive(folder, "Windows-x64", files, online, github=True)
            release_archive(
                folder, "Offline-PyTorch-cu130-x64", {}, offline, github=True
            )


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    modes = cmd.add_mutually_exclusive_group()
    modes.add_argument(
        "--stage", type=Path, help="Create a local QA tree instead of publishing."
    )
    modes.add_argument(
        "--github",
        action="store_true",
        help="Also build the two GitHub release assets.",
    )
    modes.add_argument(
        "--offline-addon",
        action="store_true",
        help="Build just the optional PyTorch ZIP.",
    )
    args = cmd.parse_args()
    build(args.stage, args.github, args.offline_addon)
