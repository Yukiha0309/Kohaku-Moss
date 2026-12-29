"""Offline, reversible Kohaku Pair Demo overlay for the official Windows 2.3.0 build."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from contextlib import contextmanager

VERSION = "0.1.0"
BASE = "2.3.0"
FILES = (
    "launcher/kohaku_pair.py",
    "launcher/core.py",
    "launcher/bridge.py",
    "launcher/web/workbench.js",
    "launcher/web/app.js",
)
VERSION_FILE = "launcher/version.json"
MANIFEST_SHA = "@MANIFEST_SHA@"
HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe(root, name):
    dest = root
    for part in name.split("/"):
        dest = dest / part
        if dest.is_symlink() or dest.is_junction():
            raise ValueError(f"不能安装到链接或重定向目录 · {name}")
    if not dest.resolve().is_relative_to(root):
        raise ValueError(f"路径超出程序目录 · {name}")
    return dest


def read(file):
    if not file.exists():
        return None
    if not file.is_file() or file.stat().st_size > 2 * 1024 * 1024:
        raise ValueError(f"文件类型或大小异常 · {file.name}")
    return file.read_bytes()


def payload(here=HERE, manifest_sha=MANIFEST_SHA):
    index = read(safe(here, "files.json"))
    if not index or digest(index) != manifest_sha:
        raise ValueError("补丁清单缺失或校验失败，请重新解压完整 Demo。")
    info = json.loads(index)
    rows = {}
    for channel in ("stable", "demo"):
        versions = rows[channel] = {}
        for name in FILES:
            if channel == "stable" and name == FILES[0]:
                versions[name] = None
                continue
            data = read(safe(here, f"{channel}/{name}"))
            if not data or digest(data) != info[channel][name]:
                raise ValueError(f"补丁文件不完整或校验失败 · {name}")
            if name.endswith(".py"):
                compile(data, name, "exec")
            versions[name] = data
    return rows


@contextmanager
def exclusive(root):
    import msvcrt

    host = safe(root, "琥珀炉.exe")
    if not host.is_file():
        raise ValueError("请把 Demo 文件夹放到与琥珀炉.exe 同一层。")
    # Hold an exclusive write handle to the executable without modifying it.
    # An active Windows image cannot be opened for writing.
    try:
        handle = host.open("r+b")
    except OSError as exc:
        raise ValueError("请先退出所有琥珀炉窗口，确认目录可写后重试。") from exc
    with handle:
        lock = safe(root, "runs/.kohaku2/task.lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a+b") as file:
            file.seek(0)
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("当前有训练或安装任务，请在任务结束后重试。") from exc
            try:
                if safe(root, ".km/workbench/pending.json").exists():
                    raise ValueError("正式版有未完成的更新，请先在更新页恢复。")
                yield
            finally:
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def replace(dest, data):
    if data is None:
        dest.unlink()
        return
    f = tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".pair-", delete=False)
    tmp = Path(f.name)
    try:
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def apply(root, mode, rows):
    if mode not in ("install", "remove", "check"):
        raise ValueError("无效的 Demo 操作。")
    root = Path(root).resolve(strict=True)
    version = json.loads(read(safe(root, VERSION_FILE)) or b"{}")
    if (
        version.get("version") != BASE
        or version.get("compatibility") != "kohaku-win-23"
    ):
        raise ValueError("此补丁仅适用于琥珀炉 2.3.0 Windows 主包。")
    with exclusive(root):
        paths = {n: safe(root, n) for n in FILES}
        before = {n: read(p) for n, p in paths.items()}
        for n, data in before.items():
            if data not in (rows["stable"][n], rows["demo"][n]):
                raise ValueError(
                    f"检测到非原版文件，未覆盖 · {n}。请在干净的 2.3.0 主包里测试。"
                )
        if mode == "check":
            return next((k for k, v in rows.items() if before == v), "partial")
        target = rows["demo" if mode == "install" else "stable"]
        order = FILES if mode == "install" else FILES[::-1]
        written = []
        try:
            for name in order:
                if before[name] == target[name]:
                    continue
                if read(paths[name]) != before[name]:
                    raise ValueError(f"文件刚刚发生变动 · {name}")
                replace(paths[name], target[name])
                written.append(name)
            if any(read(paths[n]) != target[n] for n in FILES):
                raise OSError("写入后的校验失败")
        except BaseException as exc:
            failed = []
            for name in reversed(written):
                try:
                    if read(paths[name]) != target[name]:
                        raise OSError("文件已变更")
                    replace(paths[name], before[name])
                except OSError:
                    failed.append(name)
            if failed:
                raise OSError(
                    "还原未完成，请重新运行移除工具。涉及的文件为 " + "、".join(failed)
                ) from exc
            raise
        if mode == "install":
            return "已启用 Kohaku Pair Demo 0.1.0。打开训练配置 → 专家模式 → 基本设置 → 优化器，选择 Kohaku Pair · Demo。"
        return "已移除 Demo，工作台已还原为 2.3.0。模型、环境和训练记录均保留。"


def main():
    if len(sys.argv) != 2:
        raise ValueError("请双击 Demo 文件夹内的启用或移除脚本。")
    root = Path(sys.executable).resolve().parents[3]
    if (
        root not in (HERE.parent, HERE.parent.parent, HERE.parent.parent.parent)
        or safe(root, "launcher/runtime/python/python.exe").resolve()
        != Path(sys.executable).resolve()
    ):
        raise ValueError("请将 Demo 文件夹放在琥珀炉.exe 旁，使用内置 Python 启动。")
    print("Kohaku Pair Demo", VERSION, "·", root, flush=True)
    print(apply(root, sys.argv[1], payload()))


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        SyntaxError,
        IndexError,
        AttributeError,
    ) as ex:
        print("未完成。", ex, file=sys.stderr)
        raise SystemExit(1)
