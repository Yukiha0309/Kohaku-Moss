"""Read-only exposure plans for the launcher's single-folder MOSS trainer.

The unit of work shown to the user is an optimizer step (GRAD_ACC batches).
The catalog keeps row IDs, including deleted rows, for the epoch permutation.
No trainer, model, GUI or torch import is needed in the preview subprocess.
"""

import base64
import hashlib
import json
import math
import os
import runpy
import sqlite3
import struct
import time
import zlib
from bisect import bisect_left
from contextlib import closing
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jxl", ".avif")
SIDECARS = (".txt", ".caption", ".json")
STAMPS = (
    "st_size",
    "st_mtime",
    "s1_size",
    "s1_mtime",
    "s2_size",
    "s2_mtime",
    "s3_size",
    "s3_mtime",
)
MAX_PLAN = 96 * 1024
MAX_RAW = 4 * 1024 * 1024
TTL = 15
_recent = {}


@lru_cache(maxsize=None)
def _source(name):
    # These upstream modules are standalone. Importing kohakumoss_data itself
    # also loads torch, the training loader and encoders on every UI request.
    return runpy.run_path(str(ROOT / "src" / "kohakumoss_data" / (name + ".py")))


def _integer(v, key, label, minimum=1):
    value = str(v.get(key, "")).strip()
    if not value.isdecimal() or len(value) > 12 or int(value) < minimum:
        raise ValueError(f"{label}请填写不小于 {minimum} 的整数。")
    return int(value)


def _db(path):
    # Opening a WAL database with a plain read-only handle can still create
    # -shm and -wal files. Do not inspect an uncommitted snapshot.
    wal = Path(str(path) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("缓存正在更新。")
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True))


def _catalog(path):
    """Read ONLY a committed folder catalog. Fall back to file probes on other layouts."""
    if not path.is_file():
        return [], False
    try:
        import kohakuvault as kv

        unpack = kv.DataPacker("msgpack").unpack
        with _db(path) as db:
            meta = unpack(
                db.execute(
                    "SELECT value FROM kv WHERE key=?", (b"meta:info",)
                ).fetchone()[0],
                0,
            )
            if meta["schema"] != 3 or meta["kind"] != "folder":
                return [], True
            n = int(meta["rows"])
            cols = {}
            for name in ("w", "h", *STAMPS):
                parts = db.execute(
                    "SELECT substr(payload,1,used_bytes) FROM kvault_col_data "
                    "JOIN kvault_col_blocks USING(block_id) "
                    "JOIN kvault_col_columns USING(col_id) "
                    "WHERE name=? AND dtype='i64' ORDER BY first_row",
                    (name,),
                )
                cols[name] = struct.unpack(f"<{n}q", b"".join(p[0] for p in parts))
            records = db.execute(
                "SELECT value FROM kv WHERE key>=? AND key<? ORDER BY key", (b"r", b"s")
            )
            rows = []
            for i, (blob,) in enumerate(records):
                row = unpack(blob, 0)
                rows.append(
                    (
                        row["locator"],
                        tuple(cols[k][i] for k in STAMPS),
                        (cols["w"][i], cols["h"][i]),
                        row,
                    )
                )
            if len(rows) != n:
                return [], True
            return rows, False
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        IndexError,
        sqlite3.Error,
        struct.error,
    ):
        return [], True


def _walk(folder, prefix=""):
    """Same file order and sidecar stamps as sources/folder.py and scan/walk.py."""
    dirs, files = [], {}
    with os.scandir(folder) as entries:
        for item in entries:
            if item.is_dir():
                if not item.is_symlink():
                    dirs.append(item.name)
                continue
            if item.name.lower().endswith(EXTENSIONS + SIDECARS):
                st = item.stat()
                files[item.name] = (st.st_size, st.st_mtime_ns)
    stamps = {os.path.normcase(k): v for k, v in files.items()}
    for name in sorted(files):
        if name.lower().endswith(EXTENSIONS):
            stem = os.path.splitext(name)[0]
            stamp = files[name]
            for suffix in SIDECARS:
                stamp += stamps.get(os.path.normcase(stem + suffix), (-1, -1))
            yield prefix + name, stamp
    for name in sorted(dirs):
        yield from _walk(folder / name, prefix + name + "/")


def _probe(path, stamp, txt_as):
    """Probe only new/changed files. Match folder-sidecar precedence."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            size = im.size
            # Asking Pillow for nonexistent PNG EXIF decodes the entire image.
            if im.format != "PNG" or "exif" in im.info:
                if im.getexif().get(274) in (5, 6, 7, 8):
                    size = size[::-1]
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as err:
        raise ValueError(f"无法读取 {path.name}，请检查图片格式和尺寸。") from err
    row = {}
    for i, ext in enumerate(SIDECARS, 1):
        if stamp[i * 2] < 0:
            continue
        raw = path.with_suffix(ext).read_text(encoding="utf8", errors="replace").strip()
        if ext == ".json":
            try:
                meta = json.loads(raw)
            except (ValueError, RecursionError) as err:
                raise ValueError(f"请检查 {path.stem}.json 的标注格式。") from err
            if not isinstance(meta, dict):
                raise ValueError(f"请检查 {path.stem}.json 的标注格式。")
            for key in ("caption", "text", "caption_nl"):
                if key in meta:
                    row["caption_nl"] = meta[key]
            if meta.get("tags") is not None:
                row["tags"] = meta["tags"]
            row["artist"] = meta.get("artist")
        elif ext == ".caption" or txt_as == "nl":
            row["caption_nl"] = raw
        else:
            row["tags"] = raw
    if isinstance(row.get("tags"), str):
        row["tags"] = _source("caption/tags")["split_tags"](row["tags"])
    return size, row


def _captions(row, template):
    """Per-row char estimate and inputs for the desktop's actual templates."""
    tags = [str(x) for x in row.get("tags") or []]
    text = str(row.get("caption_nl") or "")
    artist = row.get("artist")
    keep = (
        list(map(str, artist))
        if isinstance(artist, list)
        else ([str(artist)] if artist else [])
    )
    plain = len(", ".join(tags))
    nl = len(text) or (plain + (len(", ".join(keep)) + 2 if keep else 0))
    chars = {"tags": plain, "nl": nl, "mix_nl": max(nl, plain)}[template]
    # For the default budget this estimate, not the encoded length, is the
    # number used by the trainer to build its batches.
    cost = min(4096, math.ceil(chars / 3.5) + 12)
    # Only the natural template's fallback retains the artist. The desktop
    # explicitly clears keep for both the tag and mixed template's tag branch.
    return (
        cost,
        text if template != "tags" else "",
        tags,
        keep if template == "nl" else [],
    )


def _render(text, tags, keep, seed, row_id, variant):
    if text:
        return text
    rng = _source("seeds")["rng_of"]("caption", seed, row_id, variant)

    def permute(items):
        return (
            items if len(items) < 2 else [items[i] for i in rng.permutation(len(items))]
        )

    if "|||" in tags:
        index = tags.index("|||")
        keep = keep + tags[:index]
        tags = tags[index + 1 :]
    groups = [[]]
    for tag in tags:
        if tag == "%%":
            groups.append([])
        else:
            groups[-1].append(tag)
    groups = permute([permute(g) for g in groups])
    norm = _source("caption/tags")["normalizer"](True, True)
    return ", ".join(norm(t) for t in keep + [t for g in groups for t in g])


def _lengths(cache, v):
    """Read the compact length index, never the text embeddings themselves."""
    try:
        settings = json.loads((cache / "text.settings.json").read_text(encoding="utf8"))
        spec = f"{v['text_dtype']}/{v['text_precision']}/g{v['quant_group']}"
        ids = {
            s["text_encoder_id"] + "/" + s["text_encoder_spec"]
            for s in settings
            if s["text_encoder_id"] == "qwen3.5-9b"
            and s.get("cache_dtype") == "bf16"
            and s["text_encoder_spec"].split("/src:")[0] == spec
        }
        if len(ids) != 1:
            return None
        with _db(cache / "text.db") as db:
            data = db.execute(
                "SELECT value FROM kv WHERE key=?", (b"idx:lengths",)
            ).fetchone()[0]
        (n,) = struct.unpack_from("<I", data)
        if len(data) != 4 + n * 20:
            return None
        return ids.pop(), {
            data[4 + i * 16 : 20 + i * 16].hex(): struct.unpack_from(
                "<i", data, 4 + 16 * n + 4 * i
            )[0]
            for i in range(n)
        }
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        sqlite3.Error,
        struct.error,
    ):
        return None


def _scan(folder, catalog, cache, v, adaptive):
    cached, old = _catalog(catalog)
    files = dict(_walk(folder))
    ordered = {key: (stamp, size, row) for key, stamp, size, row in cached}
    for key in files:
        ordered.setdefault(key, None)
    lengths = _lengths(cache, v) if adaptive else None
    variants = _integer(v, "caption_variants", "标注变体数") if adaptive else 1
    if variants > 1024:
        raise ValueError("标注变体过多，暂不预估。")
    rows, missing = [], False
    for i, (key, entry) in enumerate(ordered.items()):
        if key not in files:
            rows.append(None)
            continue
        stamp = files[key]
        if entry and entry[0] == stamp:
            size, row = entry[1:]
        else:
            size, row = _probe(folder / key, stamp, v["txt_as"])
        estimate, text, tags, keep = _captions(row, v["caption"])
        exact = []
        if lengths:
            encoder, lookup = lengths
            for variant in range(1 if text else variants):
                rendered = _render(text, tags, keep, int(v["seed"]), i, variant)
                k = _source("seeds")["text_hash"]("text", encoder, "bf16", rendered)
                length = lookup.get(k)
                if not length:
                    missing = True
                    length = estimate
                exact.append(length)
            if min(exact) == max(exact):
                exact = exact[:1]
        rows.append([*size, estimate, *exact])
    return rows, old, missing or (adaptive and lengths is None)


def _snapshot(folder, cache, v, adaptive, previous, refresh):
    source = dict(source="folder", path=str(folder), txt_as=v["txt_as"])
    catalog = Path(_source("scan/paths")["scan_path"](str(cache), source))
    inputs = [folder, catalog]
    opts = [v["caption"], adaptive]
    if adaptive:
        inputs.extend((cache / "text.db", cache / "text.settings.json"))
        opts.extend(
            v[k]
            for k in (
                "text_dtype",
                "text_precision",
                "quant_group",
                "seed",
                "caption_variants",
            )
        )
    for item in inputs:
        opts += [str(item), item.stat().st_mtime_ns if item.exists() else 0]
    key = hashlib.sha256(repr(opts).encode()).hexdigest()[:24]
    now = time.time()
    if not refresh:
        if key in _recent and 0 <= now - _recent[key][0] < TTL:
            return _recent[key][1:]
        if previous and isinstance(previous, str) and len(previous) <= MAX_PLAN:
            try:
                unzip = zlib.decompressobj()
                raw = unzip.decompress(
                    base64.b64decode(previous, validate=True), MAX_RAW
                )
                sig, stamp, rows, old, missing = json.loads(raw)
                if (
                    unzip.eof
                    and sig == key
                    and 0 <= now - stamp < TTL
                    and isinstance(rows, list)
                    and all(
                        r is None
                        or (
                            isinstance(r, list)
                            and 3 <= len(r) <= 1027
                            and all(type(x) is int and 0 < x <= 2**31 for x in r)
                        )
                        for r in rows
                    )
                ):
                    return rows, old, missing, previous
            except (ValueError, TypeError, zlib.error, RecursionError):
                pass
    rows, old, missing = _scan(folder, catalog, cache, v, adaptive)
    # The IPC token contains only geometry and lengths, no filenames or captions.
    raw = json.dumps([key, now, rows, old, missing], separators=(",", ":")).encode()
    plan = (
        base64.b64encode(zlib.compress(raw, 1)).decode() if len(raw) < MAX_RAW else ""
    )
    if not plan or len(plan) > MAX_PLAN:
        plan = None
    _recent.clear()
    _recent[key] = (now, rows, old, missing, plan)
    return rows, old, missing, plan


def _costs(rows, area, budget, overlong):
    geo = _source("resolution/geometry")["Geometry"](area=area)

    @lru_cache(maxsize=2048)
    def tokens(w, h):
        return geo.tokens(geo.fit(w, h))

    def fit(img, txt):
        if img + txt <= budget:
            return img + txt
        if (overlong == "drop_tokens" and txt < budget) or (
            overlong == "truncate_text" and img < budget
        ):
            return budget
        return 0

    costs = {}
    for i, row in enumerate(rows):
        if row:
            img = tokens(row[0], row[1])
            choices = [fit(img, t) for t in (row[3:] or row[2:3])]
            costs[i] = choices[:1] if min(choices) == max(choices) else choices
    return costs


def _epoch(costs, row_count, seed, epoch, budget, window):
    """Folder weight is always one, except tombstones. Draw RNG before permutation,
    and apply overlong drops *after* permutation like resolution.base.Planner.
    """
    import numpy as np

    rng_of = _source("seeds")["rng_of"]
    rng = rng_of("epoch-order", seed, epoch)
    rng.random(row_count, dtype=np.float32)
    sizes = []
    for pos, item in enumerate(rng.permutation(list(costs))):
        idx = int(item)
        choices = costs[idx]
        # Center crop with no flip consumes no RNG before drawing the variant.
        choice = (
            0
            if len(choices) == 1
            else int(rng_of("item", seed, epoch, pos, idx).integers(len(choices)))
        )
        if choices[choice]:
            sizes.append(choices[choice])
    if window:
        from token_packing import choose

        batches = choose(sizes, budget, len(sizes) + 1, window)[0]
    else:
        batching = _source("resolution/batching")
        limits = batching["BatchLimits"](max_tokens=budget)
        batches = batching["greedy_tokens"](range(len(sizes)), sizes, limits)
    return [len(b) for b in batches]


def _token_plan(costs, row_count, seed, budget, window, steps, acc, goal):
    # Bound work for a huge step / exposure target typed into the desktop.
    live = [t for choices in costs.values() for t in choices if t]
    stable = (min(live) == max(live) or min(live) * 2 > budget) and all(
        len(c) == 1 or min(c) > 0 for c in costs.values()
    )
    if stable and min(live) * 2 > budget:
        return [1], sum(any(c) for c in costs.values()), False
    limit = min(2048, max(1, (50000 if window else 250000) // row_count))
    batches = []
    samples = epochs = epoch_batches = 0
    for epoch in range(limit):
        sizes = _epoch(costs, row_count, seed, epoch, budget, window)
        if not sizes:
            raise ValueError("这一轮没有可用批次，请调高 Token 预算或更改超长处理。")
        if len(batches) < steps * acc:
            epochs += 1
            epoch_batches += len(sizes)
        batches.extend(sizes)
        samples += sum(sizes)
        partial = len(batches) % acc
        if stable or (
            len(batches) >= steps * acc
            and samples >= goal
            and (not partial or samples - sum(batches[-partial:]) >= goal)
        ):
            return batches, epoch_batches / epochs, False
    return batches, epoch_batches / epochs, True


def _summarize(out, batches, epoch_batches, goal):
    """An accumulation group may straddle an epoch boundary. Count full steps."""
    acc, steps, images = out["gradAcc"], out["steps"], out["images"]
    prefix = list(accumulate(batches, initial=0))
    n = len(batches)

    def seen(step):
        cycles, rest = divmod(step * acc, n)
        return cycles * prefix[-1] + prefix[rest]

    total = seen(steps)
    period = n // math.gcd(n, acc)
    group_sizes = [seen(i + 1) - seen(i) for i in range(min(steps, period))]
    out.update(
        total=total,
        average=total / images,
        perStep=total / steps,
        epochSteps=epoch_batches / acc,
        minBatch=min(group_sizes),
        maxBatch=max(group_sizes),
    )
    if goal:
        cycles, rest = divmod(goal - 1, prefix[-1])
        needed = cycles * n + bisect_left(prefix, rest + 1)
        required = (needed + acc - 1) // acc
        out.update(
            targetSteps=required,
            targetAverage=seen(required) / images,
            targetTotal=seen(required),
        )


def estimate(form, target=None, refresh=False, previous=None):
    """Plan single-device optimizer updates. 'previous' is the prior result's opaque plan."""
    out = dict.fromkeys(
        (
            "images",
            "average",
            "perStep",
            "epochSteps",
            "total",
            "minBatch",
            "maxBatch",
            "captionTokens",
            "steps",
            "gradAcc",
            "scanned",
            "dropped",
            "targetSteps",
            "targetAverage",
            "targetTotal",
            "method",
            "plan",
        )
    )
    out["kind"] = "unavailable"
    notes = []
    v = form
    try:
        raw = str(v.get("dataset") or "").strip()
        folder = (ROOT / Path(raw).expanduser()).resolve()
        if not raw or not folder.is_dir():
            raise ValueError("请选择有效的训练集文件夹。")
        custom = str(v.get("cache_dir") or "").strip()
        cache = (
            (ROOT / Path(custom).expanduser()).resolve() if custom else folder / "cache"
        )
        adaptive = v.get("token_plan") == "adaptive"
        if adaptive and (v["batching"] != "tokens" or v["cache"] != "offline"):
            raise ValueError("自适应组批需要 Token 组批和离线缓存。")
        if v["batching"] not in ("tokens", "count"):
            raise ValueError("请选择 Token 组批或固定张数组批。")
        if v["caption"] not in ("tags", "nl", "mix_nl") or v["txt_as"] not in (
            "tags",
            "nl",
        ):
            raise ValueError("请选择有效的标注模板和文本格式。")
        if v["overlong"] not in ("drop", "drop_tokens", "truncate_text"):
            raise ValueError("请选择有效的超长处理方式。")
        out["method"] = "adaptive" if adaptive else v["batching"]
        steps = out["steps"] = _integer(v, "steps", "步数")
        acc = out["gradAcc"] = _integer(v, "grad_acc", "梯度累积")
        seed = _integer(v, "seed", "随机种子", 0)
        area = (
            _integer(v, "target_area", "目标像素", 256)
            if str(v.get("target_area") or "").strip()
            else _integer(v, "resolution", "分辨率", 16) ** 2
        )
        budget = _integer(v, "max_tokens", "Token 预算", 2)
        window = _integer(v, "pack_window", "组批窗口", 8) if adaptive else 0
        if window > 256:
            raise ValueError("组批窗口请填写 8 到 256 之间的整数。")
        rows, old, missing, out["plan"] = _snapshot(
            folder, cache, v, adaptive, previous, refresh
        )
        costs = _costs(rows, area, budget, v["overlong"])
        images = sum(any(c) for c in costs.values())
        dropped = len(costs) - images
        out.update(
            images=images,
            scanned=len(costs),
            dropped=dropped,
            captionTokens=max((r[2] for r in rows if r), default=None),
        )
        if not costs:
            raise ValueError("文件夹内未找到支持的训练图片。")
        if not images:
            raise ValueError(
                "当前预算下全部图片都会被跳过，请调高 Token 预算或更改超长处理。"
            )
        goal = 0
        if target is not None and str(target).strip():
            value = Decimal(str(target).strip())
            if not value.is_finite() or not (0 < value <= 1000000):
                raise ValueError("目标平均次数应大于 0，且不超过 100 万。")
            goal = max(1, math.ceil(value * images))
        if old:
            notes.append("缓存索引暂不可读，按文件顺序估算。")
        if missing:
            notes.append("标注缓存不全，暂按字符数估算。自适应组批前请补齐缓存。")
        if dropped:
            notes.append(f"{dropped} 张超出预算，均值仅统计可参与训练的图片。")
        if any(0 in c and len(c) > 1 for c in costs.values()):
            notes.append("部分标注变体超出预算，对应图片可能在部分轮次跳过。")
        if v["batching"] == "count":
            size = _integer(v, "batch_size", "每批张数")
            epoch_batches, tail = divmod(images, size)
            if not epoch_batches:
                raise ValueError("可用图片不足一批，请减小每批张数。")
            if tail:
                notes.append(f"每轮不足一批的 {tail} 张会跳过。")
            batches, limited = [size], False
        else:
            batches, epoch_batches, limited = _token_plan(
                costs, len(rows), seed, budget, window, steps, acc, goal
            )
            if limited:
                notes.append("步数或目标次数较大，已按前几轮组批结果推算。")
        _summarize(out, batches, epoch_batches, goal)
        out["kind"] = "estimated" if old or missing or limited else "planned"
        out["note"] = (
            "".join(notes) or "按当前训练参数和随机种子预排，单张实际次数可能不同。"
        )
    except InvalidOperation:
        out["note"] = "目标平均次数请填写正数。"
    except (ValueError, OSError, RuntimeError, TypeError, KeyError, OverflowError) as e:
        out["note"] = (
            str(e)
            if isinstance(e, ValueError) and not isinstance(e, json.JSONDecodeError)
            else f"暂时无法读取训练集或参数，请检查路径、标注和输入值。{e}"
        )
    return out
