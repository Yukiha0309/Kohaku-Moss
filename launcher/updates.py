"""Read-only release checks and user-approved updates, without Git or the training stack."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent.parent
PRODUCT = "kohaku-moss-workbench"
PUBLISHER = "Yukiha0309/Kohaku-Moss"
ASSET = "kohaku-moss-update.json"
RELEASE_INDEX = "kohaku-moss-release.json"
VERSION_FILE = "launcher/version.json"
COMPAT = "kohaku-win-23"
CORE = "78416a2"
MAX_FILE = 2 * 1024 * 1024
MAX_TOTAL = 12 * 1024 * 1024
MAX_MANIFEST = 128 * 1024
MINIMUM = {
    VERSION_FILE,
    "launcher/bridge.py",
    "launcher/core.py",
    "launcher/updates.py",
    "launcher/web/app.js",
    "launcher/web/index.html",
    "launcher/web/updates.js",
}
VERSION = re.compile(r"(0|[1-9][0-9]{0,4})\.(0|[1-9][0-9]{0,4})\.(0|[1-9][0-9]{0,4})")
SHA256 = re.compile(r"[a-f0-9]{64}")
PROGRAM = re.compile(
    r"launcher/(?:[a-z][a-z0-9_]{0,63}\.py|version\.json|web/(?:index\.html|"
    r"[a-z][a-z0-9_-]{0,63}\.(?:css|js)))"
)
HOSTS = {
    "api.github.com",
    "github.com",
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
    "raw.githubusercontent.com",
}


def repository(value):
    if not isinstance(value, str):
        raise ValueError("请填写 GitHub 仓库名。")
    name = value.strip()
    if not name:
        return ""
    name = re.sub(r"^https://github\.com/", "", name, flags=re.I)
    name = name.removesuffix("/").removesuffix(".git")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,38}/[a-zA-Z0-9._-]{1,100}", name):
        raise ValueError("请填写 用户名/仓库名，或 https://github.com/用户名/仓库名。")
    owner, repo = name.split("/")
    if owner.endswith("-") or repo in (".", "..") or repo.endswith("."):
        raise ValueError("GitHub 仓库名不正确。")
    return name


def version(value):
    m = VERSION.fullmatch(value) if isinstance(value, str) else None
    if not m:
        raise ValueError("版本号格式无效，应为 2.3.0 这样的三段数字。")
    return tuple(map(int, m.groups()))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _object(data):
    try:
        obj = json.loads(data.decode("utf-8-sig"))
    except (UnicodeError, ValueError, RecursionError):
        raise ValueError("无法读取 GitHub 发布信息或更新清单。") from None
    if not isinstance(obj, dict):
        raise ValueError("更新信息格式错误。")
    return obj


def _check_url(url):
    u = urlsplit(url)
    if u.scheme != "https" or u.netloc not in HOSTS:
        raise ValueError("下载地址不属于允许的 GitHub 服务。")


class ReleaseApiUnavailable(ValueError):
    """GitHub's anonymous REST quota can be shared by an entire network."""


class _GitHubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        # A renamed or transferred repo must be approved explicitly in Settings.
        if urlsplit(req.full_url).netloc in (
            "api.github.com",
            "raw.githubusercontent.com",
        ):
            raise ValueError("仓库地址已变更，请在设置中重新确认发布仓库。")
        original, target = urlsplit(req.full_url), urlsplit(newurl)
        if original.netloc == "github.com":
            if target.netloc == "github.com":
                prefix, sep, _ = original.path.partition("/releases/latest/download/")
                allowed = (
                    re.escape(prefix)
                    + r"/releases/download/kohaku-v[0-9.]+/"
                    + re.escape(RELEASE_INDEX)
                )
                if (
                    not sep
                    or not re.fullmatch(allowed, target.path)
                    or target.query
                    or target.fragment
                ):
                    raise ValueError("发布来源已变化，请重新确认仓库。")
            elif target.netloc not in (
                "release-assets.githubusercontent.com",
                "objects.githubusercontent.com",
            ):
                raise ValueError("发布附件地址异常。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, limit):
    _check_url(url)
    req = Request(
        url,
        headers={
            "User-Agent": "Kohaku-Moss-Workbench",
            "Accept": "application/vnd.github+json"
            if "api.github.com/" in url
            else "application/octet-stream",
        },
    )
    try:
        with build_opener(_GitHubRedirect()).open(req, timeout=25) as response:
            data = response.read(limit + 1)
            if len(data) > limit:
                raise ValueError("下载文件超过限制，已取消更新。")
            return data
    except HTTPError as e:
        if urlsplit(url).netloc == "api.github.com" and (
            e.code in (403, 429) or 500 <= e.code < 600
        ):
            raise ReleaseApiUnavailable("GitHub 版本接口暂不可用。") from None
        if e.code == 404:
            raise ValueError("找不到公开仓库、正式发布版或对应的更新文件。") from None
        if e.code in (403, 429):
            raise ValueError("GitHub 暂时限制访问，请稍后再试。") from None
        raise ValueError(f"GitHub 请求失败（HTTP {e.code}）。") from None
    except (URLError, OSError, HTTPException):
        if urlsplit(url).netloc == "api.github.com":
            raise ReleaseApiUnavailable("无法连接 GitHub 版本接口。") from None
        raise ValueError("无法连接 GitHub，请检查网络后重试。") from None


def checked_name(name):
    if (
        not isinstance(name, str)
        or not PROGRAM.fullmatch(name)
        or Path(name).stem.startswith("test_")
        or re.fullmatch(r"con|aux|nul|prn|com[1-9]|lpt[1-9]", Path(name).stem)
    ):
        raise ValueError("清单含有工作台以外的文件，已取消更新。")
    return name


def check_manifest(obj, expected):
    if (
        obj.get("product") != PRODUCT
        or obj.get("schema") != 1
        or obj.get("compatibility") != COMPAT
        or obj.get("trainer") != CORE
    ):
        raise ValueError("该版本需要新的启动程序或训练核心，请使用完整发行版。")
    version(expected)
    if obj.get("version") != expected or not re.fullmatch(
        r"[a-f0-9]{40}", str(obj.get("commit", ""))
    ):
        raise ValueError("发布标签、版本或提交信息不匹配。")
    rows = obj.get("files")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 180:
        raise ValueError("更新清单的文件数量异常。")
    files = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("发现无效的文件记录。")
        name = checked_name(row.get("path"))
        size = row.get("size")
        if (
            name in files
            or type(size) is not int
            or not 1 <= size <= MAX_FILE
            or not SHA256.fullmatch(str(row.get("sha256", "")))
        ):
            raise ValueError("更新清单的文件信息异常。")
        files[name] = row
    if (
        not MINIMUM.issubset(files)
        or sum(row["size"] for row in files.values()) > MAX_TOTAL
    ):
        raise ValueError("更新文件不全或超过轻量更新上限。")
    return files


def check_data(name, data, expected):
    text = data.decode("utf-8-sig")
    if name.endswith(".py"):
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError):
            raise ValueError(f"新版程序无法通过语法检查 · {name}") from None
    if name == VERSION_FILE:
        obj = _object(data)
        if (
            obj.get("version") != expected
            or obj.get("compatibility") != COMPAT
            or obj.get("repository")
        ):
            raise ValueError("新版程序的版本标记或兼容性有误。")


def _path(root, relative):
    p = root
    for part in relative.split("/"):
        p = p / part
        if p.is_symlink() or getattr(p, "is_junction", lambda: False)():
            raise ValueError("工作台目录包含链接或重定向，请在普通目录中更新。")
    if not p.resolve().is_relative_to(root):
        raise ValueError("文件位置异常，未执行更新。")
    return p


def _read(p, limit=MAX_FILE):
    if not p.exists():
        return None
    if not p.is_file() or p.stat().st_size > limit:
        raise ValueError("本地文件异常，请检查工作台目录。")
    return p.read_bytes()


def _atomic(p, data):
    if data is None:
        p.unlink(missing_ok=True)
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, prefix=".km-", delete=False) as f:
        new = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            new.unlink(missing_ok=True)
            raise
    try:
        os.replace(new, p)
    finally:
        new.unlink(missing_ok=True)


def _json(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _snapshot(contents, before, after):
    return _json(
        dict(
            before=before,
            after=after,
            files={
                name: base64.b64encode(data).decode("ascii")
                if data is not None
                else None
                for name, data in contents.items()
            },
        )
    )


def _decode(snapshot):
    version(snapshot["before"])
    version(snapshot["after"])
    files = snapshot["files"]
    if not isinstance(files, dict) or VERSION_FILE not in files or len(files) > 180:
        raise ValueError("备份信息损坏，未执行还原。")
    return {
        checked_name(k): None if v is None else base64.b64decode(v, validate=True)
        for k, v in files.items()
    }


class Updates:
    """The caller holds the desktop job lock throughout a check, install or undo."""

    def __init__(self, root=ROOT, download=fetch, *, notify=None):
        self.root = Path(root).resolve()
        self.download = download
        self.notify = notify or (lambda message: None)
        self.source = _path(self.root, ".km/workbench/source.json")
        self.backup = _path(self.root, ".km/workbench/previous.json")
        self.pending = _path(self.root, ".km/workbench/pending.json")

    def local(self):
        data = _read(_path(self.root, VERSION_FILE))
        info = _object(data or b"{}")
        version(info.get("version"))
        if info.get("compatibility") != COMPAT:
            raise ValueError("工作台版本不兼容。")
        return info["version"]

    def repo(self):
        data = _read(self.source, 2048)
        if data is None:
            data = _read(_path(self.root, "launcher/update-source.json"), 2048)
        if data is not None:
            # An explicit empty local source means the user opted out.
            return repository(_object(data).get("repository", ""))
        return PUBLISHER

    def info(self):
        current = self.local()
        previous = ""
        if self.backup.exists():
            try:
                snapshot = _object(_read(self.backup, MAX_TOTAL * 2))
                if snapshot.get("after") == current:
                    version(snapshot.get("before"))
                    previous = snapshot["before"]
            except (OSError, ValueError):
                pass
        return dict(
            version=current,
            repository=self.repo(),
            publisher=PUBLISHER,
            previous=previous,
            interrupted=self.pending.exists(),
        )

    def notice(self, repo):
        """Read-only background check. Never acquire the GPU lock or install."""
        if not repo or self.pending.exists() or self.repo() != repo:
            return dict(available=False)
        return self.plan(repo)[0]

    def plan(self, repo):
        if not repo:
            raise ValueError("请先在设置中保存发布仓库。")
        old = self.local()
        resources = _object(_read(_path(self.root, "launcher/resources.json")) or b"{}")
        if resources.get("trainer") != CORE:
            raise ValueError("当前训练核心与更新通道不匹配，请使用完整发行版。")
        try:
            raw_release = self.download(
                f"https://api.github.com/repos/{repo}/releases/latest", 2 * MAX_FILE
            )
        except ReleaseApiUnavailable:
            # The same public release carries a compact copy of the metadata.
            # Never fall back if the API returned invalid content or a mismatched digest.
            raw_release = self.download(
                f"https://github.com/{repo}/releases/latest/download/{RELEASE_INDEX}",
                MAX_MANIFEST,
            )
        release = _object(raw_release)
        tag = str(release.get("tag_name", ""))
        if (
            release.get("draft")
            or release.get("prerelease")
            or not tag.startswith("kohaku-v")
        ):
            raise ValueError(
                "最新发布版不是工作台正式版。请检查仓库和 kohaku-v 版本标签。"
            )
        new = tag.removeprefix("kohaku-v")
        if version(new) <= version(old):
            return dict(available=False, version=old), {}, {}
        assets = [
            a
            for a in release.get("assets") or []
            if isinstance(a, dict) and a.get("name") == ASSET
        ]
        if len(assets) != 1:
            raise ValueError(f"该版本未提供轻量更新清单 {ASSET}。")
        asset = assets[0]
        url = f"https://github.com/{repo}/releases/download/{tag}/{ASSET}"
        if (
            asset.get("state") != "uploaded"
            or type(asset.get("size")) is not int
            or not 0 < asset["size"] <= MAX_MANIFEST
            or str(asset.get("browser_download_url", "")).lower() != url.lower()
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", str(asset.get("digest", "")))
        ):
            raise ValueError("清单缺少 GitHub 哈希或下载信息不匹配。")
        raw = self.download(url, asset["size"])
        if len(raw) != asset["size"] or "sha256:" + digest(raw) != asset["digest"]:
            raise ValueError("GitHub 发布清单校验失败。")
        obj = _object(raw)
        files = check_manifest(obj, new)
        changes, original = {}, {}
        for name, row in files.items():
            prior = _read(_path(self.root, name))
            if prior is None or digest(prior) != row["sha256"]:
                changes[name] = row
                original[name] = prior
        if (
            VERSION_FILE not in changes
            or sum(len(x or b"") for x in original.values()) > MAX_TOTAL
        ):
            raise ValueError("本地版本标记或文件大小异常，已取消更新。")
        token = digest(
            _json(
                [
                    repo,
                    old,
                    new,
                    asset["digest"],
                    {
                        name: digest(content) if content is not None else None
                        for name, content in original.items()
                    },
                ]
            )
        )
        report = dict(
            available=True,
            version=new,
            count=len(changes),
            ticket=token,
            commit=obj["commit"],
            bytes=sum(row["size"] for row in changes.values()),
            notes=str(release.get("body") or "")[:1600],
        )
        return report, changes, original

    def _replace(self, data):
        for name in sorted(
            data, key=lambda x: (x == VERSION_FILE, x == "launcher/web/index.html", x)
        ):
            path = _path(self.root, checked_name(name))
            if _read(path) != data[name]:
                _atomic(path, data[name])

    def recover(self):
        if self.pending.exists():
            saved = _object(_read(self.pending, MAX_TOTAL * 2))
            restore = _decode(saved)
            self._replace(restore)
            self.pending.unlink()

    def commit(self, prior, changes, old, new):
        if any(
            _read(_path(self.root, checked_name(name))) != content
            for name, content in prior.items()
        ):
            raise ValueError("更新期间本地文件已改变，请重新检查。")
        backup = _snapshot(prior, old, new)
        _atomic(self.pending, backup)
        try:
            self._replace(changes)
            _atomic(self.backup, backup)
            self.pending.unlink()
        except BaseException:
            self.recover()
            raise
        return dict(version=new)

    def request(self, q):
        command = q.get("command")
        if self.pending.exists():
            self.recover()
            return dict(version=self.local(), recovered=True)
        if command == "save":
            repo = repository(q.get("repository", ""))
            _atomic(self.source, _json(dict(repository=repo)))
            return dict(repository=repo)
        if command == "rollback":
            saved = _object(_read(self.backup, MAX_TOTAL * 2) or b"{}")
            if saved.get("after") != self.local():
                raise ValueError("没有匹配当前版本的备份。")
            restore = _decode(saved)
            prior = {name: _read(_path(self.root, name)) for name in restore}
            return self.commit(prior, restore, saved["after"], saved["before"])
        if command not in ("check", "install"):
            raise ValueError("未知的更新操作。")
        repo = self.repo()
        if q.get("repository") != repo:
            raise ValueError("发布仓库已变更，请重新打开启动器。")
        report, changes, prior = self.plan(repo)
        if command == "check":
            return report
        if (
            not report["available"]
            or not q.get("ticket")
            or q["ticket"] != report["ticket"]
        ):
            raise ValueError("发布版或本地文件已变化，请重新检查更新。")

        def download_file(name, row):
            url = f"https://raw.githubusercontent.com/{repo}/{report['commit']}/{name}"
            data = self.download(url, row["size"])
            if len(data) != row["size"] or digest(data) != row["sha256"]:
                raise ValueError(f"文件校验失败 · {name}，未替换原文件。")
            check_data(name, data, report["version"])
            return name, data

        # Bound simultaneous requests. All writes happen on the caller thread,
        # after every file has passed validation and the job lock is still held.
        staged = {}
        self.notify(f"正在下载并校验 · 0 / {len(changes)}")
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = [
                pool.submit(download_file, name, row) for name, row in changes.items()
            ]
            try:
                for task in as_completed(tasks):
                    name, data = task.result()
                    staged[name] = data
                    self.notify(f"已校验 {len(staged)} / {len(changes)} 个文件")
            finally:
                for task in tasks:
                    task.cancel()
        self.notify("正在备份并替换工作台文件，请保持启动器打开…")
        return self.commit(prior, staged, self.local(), report["version"])


def standalone():
    """Recover an interrupted update without starting the UI or contacting GitHub."""
    import argparse
    import msvcrt

    parser = argparse.ArgumentParser(description="琥珀炉工作台离线恢复")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--recover", action="store_true", help="恢复上次未写完的更新")
    group.add_argument("--rollback", action="store_true", help="离线还原最近一次更新")
    args = parser.parse_args()
    client = Updates(Path.cwd(), notify=print)
    if not _path(client.root, "launcher/resources.json").is_file():
        raise ValueError("请在琥珀炉主目录中运行。")
    lock = _path(client.root, "runs/.kohaku2/task.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as stream:
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise ValueError("任务正在运行，请等任务结束并关闭启动器。") from None
        if args.recover:
            if not client.pending.exists():
                print("未发现中断的更新。")
                return
            client.recover()
            print("已恢复原文件。")
            return
        if client.pending.exists():
            raise ValueError("上次更新中断，请先运行 --recover。")
        if args.rollback:
            if input("关闭启动器后，输入 YES 还原上一版工作台文件 > ").strip() == "YES":
                print(
                    "已还原至 v" + client.request(dict(command="rollback"))["version"]
                )
            return


if __name__ == "__main__":
    try:
        standalone()
    except (ValueError, OSError, KeyError, TypeError) as e:
        raise SystemExit(str(e)) from None
