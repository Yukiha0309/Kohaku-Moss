"""Read-only MOSS sample gallery. Only the bridge chooses the run directory."""

import base64
import hashlib
import io
import json
import os
import re
import stat
import struct
import zlib
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

_STEP = re.compile(r"step_([0-9]{1,12})")
_PICTURE = re.compile(r"([0-9]{3,8})\.png")
_MAX_PIXELS = 64_000_000
_MAX_FILE = 128 * 1024 * 1024
_MAX_SETTINGS = 2 * 1024 * 1024
_MAX_PROMPT = 4096
_MAX_THUMBS = 12
_MESSAGE = 6_000_000  # Allow extra space for the bridge and C# JSON envelope.
_IEND = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"


def _plain(info):
    return not (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _directory(path):
    try:
        info = path.lstat()
        return (
            stat.S_ISDIR(info.st_mode)
            and _plain(info)
            and path.resolve(strict=True) == path
        )
    except (OSError, RuntimeError):
        return False


def _root(folder):
    folder = Path(folder).absolute()
    root = folder / "samples"
    return root if _directory(folder) and _directory(root) else None


def _steps(root):
    """Resolve numeric steps identically in the index and in preview requests."""
    found = {}
    try:
        for path in root.iterdir():
            match = _STEP.fullmatch(path.name)
            if match and _directory(path):
                step = int(match[1])
                if step not in found or path.name == f"step_{step:08d}":
                    found[step] = path
                elif found[step].name != f"step_{step:08d}":
                    found[step] = min(found[step], path)
    except OSError:
        pass
    return found


def _step(root, step):
    if step == -1:
        return root
    canonical = root / f"step_{step:08d}"
    return canonical if _directory(canonical) else _steps(root).get(step)


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _opener(path, flags):
    return os.open(
        path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )


@contextmanager
def _read(path, limit):
    # Also reject NTFS junctions/reparse points and hard links. Check the opened
    # descriptor and path again so a replacement during a poll is never returned.
    before = path.lstat()
    if (
        not _plain(before)
        or not stat.S_ISREG(before.st_mode)
        or before.st_nlink != 1
        or not 0 < before.st_size <= limit
        or path.resolve(strict=True) != path
    ):
        raise ValueError("不可读取的采样文件。")
    with open(path, "rb", opener=_opener) as stream:
        if not os.path.samestat(before, os.fstat(stream.fileno())):
            raise ValueError("采样文件已替换。")
        yield stream, _signature(before)
        after = path.lstat()
        if (
            not _plain(after)
            or after.st_nlink != 1
            or _signature(after) != _signature(before)
        ):
            raise ValueError("采样文件正在更新。")


def _settings(directory):
    try:
        with _read(directory / "settings.json", _MAX_SETTINGS) as (stream, _):
            data = json.loads(stream.read(_MAX_SETTINGS + 1).decode("utf-8-sig"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError, RuntimeError):
        pass
    # PNGs are written before settings.json. Retry missing metadata on the next poll.
    return {}


def _item(data, key, number):
    values = data.get(key)
    if isinstance(values, list) and number < len(values):
        return values[number]
    return None


def _seed(value):
    if isinstance(value, str) and re.fullmatch(r"-?[0-9]{1,20}", value):
        value = int(value)
    if type(value) is not int or not -(2**63) <= value < 2**64:
        return None
    # A JSON number in WebView is an IEEE double. Keep all digits of 64-bit seeds.
    return str(value) if abs(value) >= 2**53 else value


def _header(stream, signature):
    # Polling should cost two small reads per PNG, even for a multi-step grid.
    header = stream.read(33)
    if (
        len(header) != 33
        or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        or zlib.crc32(header[12:29]) != int.from_bytes(header[29:], "big")
    ):
        raise ValueError("采样图文件头不完整。")
    width, height = struct.unpack(">II", header[16:24])
    if not 0 < width * height <= _MAX_PIXELS or max(width, height) > 65535:
        raise ValueError("采样图像尺寸超出限制。")
    stream.seek(-len(_IEND), io.SEEK_END)
    if stream.read(len(_IEND)) != _IEND:
        raise ValueError("采样图像尚未写完。")
    rev = hashlib.blake2s(str(signature).encode("ascii"), digest_size=12).hexdigest()
    return dict(width=width, height=height, rev=rev)


def _describe(path):
    try:
        with _read(path, _MAX_FILE) as (stream, signature):
            return dict(name=path.name, **_header(stream, signature))
    except (OSError, ValueError, RuntimeError):
        return None


def _pictures(directory):
    try:
        matches = (
            (int(match[1]), path)
            for path in directory.iterdir()
            if (match := _PICTURE.fullmatch(path.name))
        )
        return sorted(matches)
    except OSError:
        return []


def index(folder: Path) -> dict:
    """Newest first. Neither the per-step sheet nor the global grid counts as a sample."""
    result = dict(rounds=[], count=0, grid=None, truncated=False)
    root = _root(folder)
    if root is None:
        return result
    result["grid"] = _describe(root / "grid.png")
    remaining = _MESSAGE - 1024
    for step, directory in sorted(_steps(root).items(), reverse=True):
        files = []
        data = _settings(directory) if remaining > 0 else {}
        for number, path in _pictures(directory):
            item = _describe(path)
            if not item:
                continue
            result["count"] += 1
            if remaining <= 0:
                result["truncated"] = True
                continue
            prompt = _item(data, "prompts", number)
            if not isinstance(prompt, str):
                prompt = ""
            if len(prompt) > _MAX_PROMPT:
                prompt = prompt[:_MAX_PROMPT] + "…"
                result["truncated"] = True
            item.update(
                index=number,
                prompt=prompt.encode("utf-8", "replace").decode("utf-8"),
                seed=_seed(_item(data, "seeds", number)),
            )
            # ASCII-escaped JSON is an upper bound for UTF-8 and UTF-16 transport.
            remaining -= len(json.dumps(item, ensure_ascii=True)) + 2
            if not files:
                remaining -= 512  # round fields including the optional sheet
            if remaining < 0:
                result["truncated"] = True
                continue
            files.append(item)
        if files:
            result["rounds"].append(
                dict(
                    step=step,
                    baseline=step == 0,
                    files=files,
                    sheet=_describe(directory / "sheet.png"),
                )
            )
    return result


def _jpeg(source, large):
    side = 2560 if large else 480
    # Bound each encoded result independently. Even 12 noisy images must fit.
    limit = (_MESSAGE - 16_384) * 3 // 4 // (1 if large else _MAX_THUMBS)
    source.thumbnail((side, side), Image.Resampling.LANCZOS)
    with source.convert("RGB") as image:
        image.info.clear()
        for quality in (92, 80, 68) if large else (84, 72):
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=quality)
            if output.tell() <= limit:
                src = "data:image/jpeg;base64," + base64.b64encode(
                    output.getbuffer()
                ).decode("ascii")
                return dict(src=src, width=image.width, height=image.height)
            image.thumbnail((side * 3 // 4, side * 3 // 4), Image.Resampling.LANCZOS)
    raise ValueError("预览图片过大。")


def images(folder: Path, step: int, names: list[str], large: bool = False) -> dict:
    """Re-encode only selected PNGs. Step -1 exclusively addresses samples/grid.png."""
    if type(step) is not int or not -1 <= step < 10**12 or type(large) is not bool:
        raise ValueError("采样轮次或预览模式无效。")
    if not isinstance(names, list) or len(names) > (1 if large else _MAX_THUMBS):
        raise ValueError("每次最多预览 12 张缩略图或 1 张大图。")
    for name in names:
        if not isinstance(name, str) or not (
            name == "grid.png"
            if step == -1
            else name == "sheet.png" or _PICTURE.fullmatch(name)
        ):
            raise ValueError("采样图像名称无效。")
    result = dict(step=step, images=[])
    root = _root(folder)
    if root is None or not names:
        return result
    directory = _step(root, step)
    if directory is None:
        return result
    for name in dict.fromkeys(names):
        try:
            with _read(directory / name, _MAX_FILE) as (stream, signature):
                meta = _header(stream, signature)
                stream.seek(0)
                with Image.open(stream, formats=("PNG",)) as source:
                    if source.size != (meta["width"], meta["height"]):
                        continue
                    preview = _jpeg(source, large)
            result["images"].append(dict(name=name, rev=meta["rev"], **preview))
        except (
            OSError,
            ValueError,
            RuntimeError,
            SyntaxError,
            Image.DecompressionBombError,
            zlib.error,
        ):
            # A live sample can disappear, change size, or be only partly written.
            continue
    return result
