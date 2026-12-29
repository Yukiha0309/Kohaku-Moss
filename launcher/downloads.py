"""Manifest-pinned HTTPS downloads for the local launcher (standard library only).

The caller supplies trusted URLs, length and SHA256. No URL is persisted.
Callbacks are outside network exception handling so cancellation always propagates.
"""

import hashlib
import http.client
import os
import re
import shutil
import stat
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

Progress = Callable[[int, int], None]
CheckStop = Callable[[], None]
_BLOCK = 1024 * 1024
_TIMEOUT = 25
_ATTEMPTS = 3


def _expected(size, sha256):
    if type(size) is not int or size <= 0:
        raise ValueError("下载清单缺少有效的文件长度。")
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise ValueError("下载清单缺少有效的 SHA256。")
    return sha256.lower()


def _regular(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    # On Windows even a junction or an unusual reparse point must not redirect I/O.
    if (
        not stat.S_ISREG(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(
            f"请检查 {path.name}，下载目标和临时文件必须是普通文件，不能是链接。"
        )
    return info


def _identity(info):
    return (
        None
        if info is None
        else (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    )


def _unchanged(path, original):
    if _identity(_regular(path)) != _identity(original):
        raise ValueError(f"操作期间 {path.name} 已被其他程序修改，请重新检查。")


def _matches(stream, size, expected, progress, check_stop):
    stream.seek(0)
    original = os.fstat(stream.fileno())
    h = hashlib.sha256()
    read = 0
    while read < size:
        check_stop()
        chunk = stream.read(min(size - read, _BLOCK))
        if not chunk:
            return False
        h.update(chunk)
        read += len(chunk)
        if progress:
            progress(read, size)
    check_stop()
    if _identity(os.fstat(stream.fileno())) != _identity(original):
        raise ValueError("校验期间文件已变化，未使用这份文件。")
    return not stream.read(1) and h.hexdigest() == expected


def verify(
    path: Path, size: int, sha256: str, progress: Progress, check_stop: CheckStop
) -> bool:
    """Check the full contents of a local file, without creating or changing it."""
    path = Path(path)
    expected = _expected(size, sha256)
    check_stop()
    info = _regular(path)
    if info is None or info.st_size != size:
        return False
    progress(0, size)
    with path.open("rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ValueError("校验期间文件已被替换。")
        result = _matches(stream, size, expected, progress, check_stop)
    _unchanged(path, info)
    return result


def _https(url):
    if not isinstance(url, str) or re.search(r"[\x00-\x20\x7f\\]", url):
        return False
    try:
        parsed = urlsplit(url)
        return bool(
            parsed.scheme == "https"
            and parsed.hostname
            and parsed.username is None
            and parsed.port != 0
        )
    except ValueError:
        return False


class _SourceError(Exception):
    def __init__(self, message, *, retry=True, full=False):
        super().__init__(message)
        self.retry = retry
        self.full = full


class _HTTPSOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _https(newurl):
            fp.close()
            raise _SourceError("下载源重定向到了不安全的地址。", retry=False)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url, offset):
    headers = {"Accept-Encoding": "identity", "User-Agent": "KohakuMossTrainer"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        request = Request(url, headers=headers)
        return build_opener(_HTTPSOnly()).open(request, timeout=_TIMEOUT)
    except HTTPError as exc:
        code = exc.code
        with suppress(OSError, http.client.HTTPException):
            exc.close()
        restart = code == 416 and bool(offset)
        raise _SourceError(
            f"下载源返回 HTTP {code}。",
            retry=restart or code in (408, 425, 429) or 500 <= code < 600,
            full=restart,
        ) from None
    except (OSError, http.client.HTTPException, ValueError):
        raise _SourceError("无法连接下载源或连接超时。") from None


def _range(response, offset, size):
    if not _https(response.geturl()):
        raise _SourceError("下载源使用了不安全的地址。", retry=False)
    headers = response.headers
    if headers.get("Content-Encoding", "identity").lower().strip() != "identity":
        raise _SourceError("下载源返回了非原始文件编码。", retry=False)
    if response.status == 200:
        # A server may legally ignore Range. Never append its full body.
        start, end = 0, size
    elif response.status == 206:
        bounds = re.fullmatch(
            r"bytes (\d{1,20})-(\d{1,20})/(\d{1,20})",
            headers.get("Content-Range", "").strip(),
            re.I,
        )
        if (
            not bounds
            or int(bounds[1]) != offset
            or int(bounds[3]) != size
            or not offset <= int(bounds[2]) < size
        ):
            raise _SourceError(
                "下载源返回的续传区间与清单不符。", retry=bool(offset), full=True
            )
        start, end = offset, int(bounds[2]) + 1
    else:
        raise _SourceError("下载源未返回文件。", retry=False)
    length = headers.get("Content-Length")
    if length is not None and (
        not re.fullmatch(r"\d{1,20}", length.strip()) or int(length) != end - start
    ):
        raise _SourceError("下载源返回的长度与清单不符。", retry=False)
    return start, end


def _space(directory, needed):
    if shutil.disk_usage(directory).free < needed:
        raise OSError(
            f"磁盘可用空间不足，剩余内容需要 {(needed + 2**20 - 1) // 2**20:,} MiB。"
        )


def _segment(url, path, stream, offset, size, progress, check_stop):
    check_stop()
    response = _open(url, offset)
    try:
        start, end = _range(response, offset, size)
        if start == 0:
            stream.seek(0)
            stream.truncate()
            progress(0, size)
        _space(path.parent, size - start)
        while True:
            check_stop()
            try:
                chunk = response.read(min(_BLOCK, end - stream.tell() + 1))
            except (OSError, http.client.HTTPException):
                raise _SourceError("下载连接中断或读取超时。") from None
            if not chunk:
                if stream.tell() != end:
                    raise _SourceError("下载内容不完整。")
                return
            if stream.tell() + len(chunk) > end:
                stream.truncate(start)
                stream.seek(start)
                raise _SourceError("下载内容超出了声明的长度。", retry=False)
            if stream.write(chunk) != len(chunk):
                raise OSError("无法完整写入下载文件。")
            progress(stream.tell(), size)
    finally:
        with suppress(OSError, http.client.HTTPException):
            response.close()


def _transfer(path, stream, urls, size, expected, progress, check_stop):
    offset = stream.seek(0, os.SEEK_END)
    if offset > size:
        raise ValueError(f"临时文件 {path.name} 超出预期大小，已保留，请检查是否重名。")
    if offset:
        progress(offset, size)
    if offset == size:
        if _matches(stream, size, expected, None, check_stop):
            return
        stream.seek(0)
        stream.truncate()
    _space(path.parent, size - stream.tell())
    last = "未获得可用的下载内容。"
    for url in urls:
        restart = False
        for attempt in range(_ATTEMPTS):
            resumed = stream.tell() > 0 and not restart
            try:
                while stream.tell() < size:
                    _segment(
                        url,
                        path,
                        stream,
                        0 if restart else stream.tell(),
                        size,
                        progress,
                        check_stop,
                    )
                    restart = False
                stream.flush()
                os.fsync(stream.fileno())
                # Verify actual persisted bytes, including the old prefix and any
                # bytes obtained from a different mirror, before publication.
                if _matches(stream, size, expected, None, check_stop):
                    return
                stream.seek(0)
                stream.truncate()
                # A mixed file might only have a bad prefix; give this mirror a
                # clean attempt. Don't redownload a bad full file from one URL.
                raise _SourceError("文件 SHA256 校验失败。", retry=resumed)
            except _SourceError as error:
                last = str(error)
                if not error.retry:
                    break
                restart = error.full
            if attempt + 1 < _ATTEMPTS:
                for _ in range(2**attempt):
                    check_stop()
                    time.sleep(0.2)
    check_stop()
    raise OSError(f"所有下载源均未成功。{last}")


@contextmanager
def _exclusive(part):
    # O_TEMPORARY releases even on an abrupt Windows process exit. A second
    # writer must not truncate a live .part or a lock owned by another job.
    path = part.with_name(part.name + ".lock")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_TEMPORARY", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except (FileExistsError, PermissionError):
        raise ValueError(
            f"临时文件 {path.name} 已被占用或无法写入，请检查其他下载任务和权限。"
        ) from None
    try:
        yield
    finally:
        os.close(fd)
        if not hasattr(os, "O_TEMPORARY"):
            path.unlink(missing_ok=True)


def _publish(part, path, original, check_stop):
    _unchanged(path, original)
    if original is None:
        if os.name == "nt":
            part.rename(path)  # Windows never overwrites a racing destination.
        else:
            os.link(part, path, follow_symlinks=False)
            part.unlink()
        return
    verified = _regular(part)
    backup = path.with_name(path.name + ".bak-" + uuid.uuid4().hex[:12])
    # Prefer an atomic replacement while the backup still references the old
    # contents. Removable filesystems may not support hard links.
    try:
        os.link(path, backup, follow_symlinks=False)
    except FileExistsError:
        raise ValueError("备份文件已存在，未覆盖原文件。") from None
    except OSError:
        # Keep the original in place through an interrupted copy or power loss.
        _space(path.parent, original.st_size)
        out = backup.open("xb")
        try:
            with out, path.open("rb") as source:
                if not os.path.samestat(original, os.fstat(source.fileno())):
                    raise ValueError("备份期间源文件已被替换。")
                while block := source.read(_BLOCK):
                    check_stop()
                    out.write(block)
                out.flush()
                os.fsync(out.fileno())
            _unchanged(path, original)
            check_stop()
        except BaseException:
            backup.unlink(missing_ok=True)
            raise
    _unchanged(path, original)
    _unchanged(part, verified)
    part.replace(path)


def ensure(
    path: Path,
    urls: list[str],
    size: int,
    sha256: str,
    progress: Progress,
    check_stop: CheckStop,
    *,
    repair: bool = False,
) -> str:
    """Verify an existing file or atomically publish a verified download."""
    path = Path(path)
    expected = _expected(size, sha256)
    check_stop()
    original = _regular(path)
    if original is not None:
        if verify(path, size, expected, progress, check_stop):
            return "existing"
        if repair is not True:
            raise ValueError(
                f"已有文件 {path.name} 大小或 SHA256 校验不符，已保留。请确认后使用修复。"
            )
    if not urls or not all(_https(url) for url in urls):
        raise ValueError("下载清单需要有效的 HTTPS 地址。")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with _exclusive(part):
        _unchanged(path, original)
        info = _regular(part)
        if info is not None and info.st_nlink > 1:
            raise ValueError("下载临时文件存在其他硬链接，已保留。")
        with part.open("r+b" if info else "x+b") as stream:
            if info and not os.path.samestat(info, os.fstat(stream.fileno())):
                raise ValueError("临时文件已被替换。")
            _transfer(part, stream, urls, size, expected, progress, check_stop)
            verified = os.fstat(stream.fileno())
        current = _regular(part)
        if (
            current is None
            or not os.path.samestat(verified, current)
            or current.st_size != size
            or current.st_nlink > 1
        ):
            raise ValueError("下载临时文件已变化，未发布。")
        check_stop()
        _unchanged(part, current)
        _publish(part, path, original, check_stop)
    return "downloaded"
