"""Generate a GitHub Release manifest from a committed workbench, never from runs."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import package
import updates

ROOT = Path(__file__).resolve().parents[2]


def sources():
    paths = [
        p
        for p in package.COMMON
        if p.startswith("launcher/web/") or p == updates.VERSION_FILE
    ]
    paths.extend(f"launcher/{name}.py" for name in package.BACKEND)
    return sorted(updates.checked_name(path) for path in paths)


def release_index(repo, tag, data, notes=""):
    """Equivalent release metadata for users without remaining anonymous API quota."""
    path = f"https://github.com/{repo}/releases/download/{tag}/{updates.ASSET}"
    asset = dict(
        name=updates.ASSET,
        browser_download_url=path,
        digest="sha256:" + updates.digest(data),
        state="uploaded",
        size=len(data),
    )
    return dict(
        tag_name=tag, draft=False, prerelease=False, body=notes[:1600], assets=[asset]
    )


def manifest(commit, files, trainer):
    meta = json.loads(files[updates.VERSION_FILE].decode("utf-8-sig"))
    v = meta["version"]
    assets = []
    for name, data in sorted(files.items()):
        updates.checked_name(name)
        updates.check_data(name, data, v)
        text = data.decode("utf-8-sig").lower().replace("\\", "/")
        if any(
            path in text
            for path in (ROOT.as_posix().lower(), Path.home().as_posix().lower())
        ):
            raise ValueError(f"请先移除本机路径 · {name}")
        assets.append(dict(path=name, size=len(data), sha256=updates.digest(data)))
    obj = dict(
        product=updates.PRODUCT,
        schema=1,
        version=v,
        commit=commit,
        compatibility=meta["compatibility"],
        trainer=trainer,
        files=assets,
    )
    updates.check_manifest(obj, v)
    return obj


def git(*args, check=True):
    # On Windows an earlier environment restore in the parent can discard
    # empty values from the native block. Preserve Git's complete config pairs.
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        check=check,
        capture_output=True,
        env=os.environ.copy(),
    )


def check_private(paths):
    private = []
    for path in paths:
        name = path.lower()
        if (
            name.startswith(
                (".km/", "runs/", ".venv/", "launcher/runtime/", "configs/user/")
            )
            or name == "launcher/update-source.json"
            or (
                name.startswith("frontend/desktop_")
                and (name.endswith((".json", ".log")) or ".bak" in name)
            )
            or name.endswith((".safetensors", ".ckpt", ".pt"))
        ):
            private.append(path)
    if private:
        raise ValueError(
            "提交中包含本机数据或模型，请检查后再发布\n" + "\n".join(private[:12])
        )


def committed_manifest():
    commit = git("rev-parse", "--verify", "HEAD^{commit}").stdout.decode().strip()
    check_private(
        git("ls-tree", "-rz", "--name-only", commit).stdout.decode("utf-8").split("\0")
    )
    paths = sources()
    guards = [
        "launcher/resources.json",
        "launcher/src/package.py",
        "launcher/src/publish_update.py",
    ]
    missing = [
        n
        for n in [*paths, *guards]
        if git("cat-file", "-e", f"{commit}:{n}", check=False).returncode
    ]
    if missing:
        raise ValueError(
            "以下发布文件还没有提交，请先审核并提交\n" + "\n".join(missing)
        )
    if git("diff", "--quiet", "HEAD", "--", *paths, *guards, check=False).returncode:
        raise ValueError("工作台文件尚有未提交的更改，请先审核并提交。")
    # git show emits blob bytes, unaffected by local Windows CRLF checkout.
    blobs = {p: git("show", f"{commit}:{p}").stdout for p in paths}
    return manifest(commit, blobs, package.CATALOG["trainer"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="只写入发布清单")
    parser.add_argument(
        "--publish", action="store_true", help="使用 gh 在指定仓库新建公开 Release"
    )
    parser.add_argument(
        "--repo", help="发布时显式指定 用户名/仓库名，本地生成时默认使用工作台内置仓库"
    )
    parser.add_argument("--notes", type=Path, help="要公开的发行说明文件")
    args = parser.parse_args()
    if args.publish and args.write:
        parser.error("--write 与 --publish 只能选一个。")
    if args.publish:
        if (
            not args.repo
            or not args.notes
            or not args.notes.is_file()
            or not shutil.which("gh")
        ):
            parser.error("发布需要 --repo、--notes 和已登录的 GitHub CLI。")
    repo = updates.repository(args.repo if args.repo is not None else updates.PUBLISHER)
    if not repo:
        parser.error("请指定公开仓库。")
    obj = committed_manifest()
    tag = "kohaku-v" + obj["version"]
    data = (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()
    if len(data) > updates.MAX_MANIFEST:
        raise ValueError("清单过大。")
    print(
        f"{tag} · {len(obj['files'])} 个工作台文件 · 清单 {len(data):,} 字节 · {obj['commit']}"
    )
    if not args.write and not args.publish:
        print("检查通过。未写入、上传或发布。")
        return
    target = ROOT / "dist" / "workbench" / updates.ASSET
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    print(target)
    index = target.with_name(updates.RELEASE_INDEX)
    notes = args.notes.read_text(encoding="utf-8-sig") if args.notes else ""
    index.write_bytes(
        (
            json.dumps(
                release_index(repo, tag, data, notes), ensure_ascii=False, indent=2
            )
            + "\n"
        ).encode()
    )
    print(index)
    if args.publish:
        remote = json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}"]))
        if (
            remote.get("private") is not False
            or remote.get("full_name", "").lower() != repo.lower()
        ):
            raise ValueError("请指定自己的公开 GitHub 仓库。")
        found = json.loads(
            subprocess.check_output(
                ["gh", "api", f"repos/{repo}/commits/{obj['commit']}"]
            )
        )
        if found["sha"] != obj["commit"]:
            raise ValueError("请先将本次提交推送至发布仓库。")
        subprocess.run(
            [
                "gh",
                "release",
                "create",
                tag,
                str(target),
                str(index),
                "--repo",
                repo,
                "--target",
                obj["commit"],
                "--title",
                "琥珀炉 · Kohaku Moss " + obj["version"],
                "--notes-file",
                str(args.notes),
                "--latest",
            ],
            check=True,
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        raise SystemExit(str(e)) from None
