"""Read-only local material inspection. Splits are explicit, separate copies."""

import base64
import hashlib
import os
import re
import shutil
import uuid
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from core import STATE, read, write

STOP = set(
    "and in the with on a an of is are to for it at her his from this she he they there behind wearing image picture girl woman man character photo has have into around can its that by which their or dark light long short some appears against front while scene background hair eyes face holding person very one two white black".split()
)
PARTS = {
    "景别": {
        "特写": "close up|close-up|portrait|headshot|特写|肖像",
        "半身": "upper body|waist up|half body|半身",
        "全身": "full body|full-body|full length|全身",
    },
    "背景": {
        "室内": "indoor|room|interior|室内|bedroom|kitchen|hallway",
        "室外": "outdoor|street|sky|mountain|park|outside|户外|室外|city|beach",
        "纯色": "plain background|simple background|solid background|white background|白底|纯色",
    },
    "服装": {
        "制服": "uniform|制服",
        "裙装": "dress|skirt|裙",
        "盔甲": "armor|armour|甲胄",
        "便装": "casual|t-shirt|jeans|便装",
    },
    "视角": {
        "侧面": "side view|profile view|from side|侧面",
        "背面": "back view|from behind|背面",
        "正面": "front view|facing the viewer|正面|looking at viewer|looking at the camera",
    },
}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sidecars(p):
    return [
        p.with_suffix(s)
        for s in (".txt", ".caption", ".json")
        if p.with_suffix(s).is_file()
    ]


def caption(p, kind):
    from kohakumoss_data.sources.base import apply_sidecars

    row = SimpleNamespace(tags=[], caption_nl="", json={})
    for file in sidecars(p):
        if file.is_symlink() or file.stat().st_size > 4 * 1024 * 1024:
            raise ValueError("标注文件过大或是链接")
    apply_sidecars(row, str(p.with_suffix("")), kind)
    tags = [str(t).strip().lower() for t in row.tags if str(t).strip()]
    return str(row.caption_nl or ""), tags


def pixels(p):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(p) as raw:
        if raw.width * raw.height > 80_000_000:
            raise ValueError("图像过大")
        image = ImageOps.exif_transpose(raw).convert("RGB")
    w, h = image.size
    image.thumbnail((224, 224), Image.Resampling.LANCZOS)
    gray = image.convert("L")
    patch = np.asarray(gray.resize((9, 8)), dtype="float32")
    dh = int.from_bytes(np.packbits(patch[:, 1:] > patch[:, :-1]).tobytes(), "big")
    a = np.asarray(gray.resize((160, 160)), dtype="float32")
    lap = 4 * a[1:-1, 1:-1] - a[2:, 1:-1] - a[:-2, 1:-1] - a[1:-1, 2:] - a[1:-1, :-2]
    edges = abs(lap)
    sharp = round(float(lap.var()), 1)
    center = round(float(edges[39:119, 39:119].sum() / max(1, edges.sum())), 3)
    mean = np.asarray(image.resize((1, 1)))[0, 0].tolist()
    hsv = np.asarray(image.convert("HSV").resize((48, 48)))
    sat, bri = [round(float(hsv[:, :, i].mean())) for i in (1, 2)]
    palette = np.asarray(image.resize((3, 3))).ravel().tolist()
    return dict(
        w=w,
        h=h,
        dh=dh,
        sharp=sharp,
        center=center,
        rgb=mean,
        sat=sat,
        bri=bri,
        palette=palette,
        ratio="横构图" if w > 1.12 * h else "竖构图" if h > 1.12 * w else "近方形",
    )


def group_images(items):
    # Five disjoint hash slices guarantee retrieval up to four bit flips.
    buckets = defaultdict(list)
    first = {}
    unique = []
    for i, r in enumerate(items):
        if r["sha"] in first:
            r["dup"] = first[r["sha"]]
            r["group"] = items[r["dup"]]["group"]
            continue
        first[r["sha"]] = i
        unique.append(i)
        r["group"] = i
        code = r["dh"]
        keys = [(k, (code >> (13 * k)) & 8191) for k in range(5)]
        seen = set()
        for key in keys:
            for j in buckets[key]:
                if j in seen:
                    continue
                seen.add(j)
                t = items[j]
                if (code ^ t["dh"]).bit_count() > 4 or abs(
                    r["w"] * t["h"] / (r["h"] * t["w"]) - 1
                ) > 0.09:
                    continue
                if (
                    sum(abs(x - y) for x, y in zip(t["palette"], r["palette"]))
                    > 27 * 17
                ):
                    continue
                r["near"] = j
                r["group"] = t["group"]
                break
            if "near" in r:
                break
        for k in keys:
            buckets[k].append(i)
    return unique


def clusters(items, ids):
    import numpy as np

    x = np.array(
        [
            [
                *items[i]["rgb"],
                items[i]["sat"],
                items[i]["bri"],
                min(200, items[i]["sharp"] ** 0.5 * 3),
                items[i]["center"] * 250,
            ]
            for i in ids
        ]
    )
    centers = x[[0]]
    for _ in range(1, min(5, max(1, len(ids) // 6))):
        d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(2).min(1)
        if d.max() < 25**2:
            break
        centers = np.vstack([centers, x[d.argmax()]])
    for _ in range(12):
        idx = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(2).argmin(1)
        centers = np.array(
            [
                x[idx == i].mean(0) if (idx == i).any() else c
                for i, c in enumerate(centers)
            ]
        )
    result = []
    for i, c in enumerate(centers):
        members = [j for j, k in zip(ids, idx) if k == i]
        if not members:
            continue
        for j in members:
            items[j]["cluster"] = len(result)
        label = ("明亮" if c[4] > 175 else "低调" if c[4] < 100 else "中间调") + (
            " · 低饱和" if c[3] < 68 else " · 高饱和" if c[3] > 140 else " · 自然色"
        )
        result.append(dict(rgb=[round(v) for v in c[:3]], name=label, n=len(members)))
    for r in items:
        if "dup" in r:
            r["cluster"] = items[r["dup"]]["cluster"]
    return result


def partition(items, ids, pct):
    groups = defaultdict(list)
    for i in ids:
        groups[items[i]["group"]].append(i)
    ordered = sorted(groups, key=lambda i: items[i]["sha"])
    target = max(1, round(len(ids) * pct / 100)) if len(ordered) > 1 else 0
    n = 0
    val = set()
    for k in ordered[:-1]:
        if n >= target:
            break
        if n > 0 and abs(n + len(groups[k]) - target) > target - n:
            continue
        val.add(k)
        n += len(groups[k])
    for r in items:
        r["split"] = "重复" if "dup" in r else "验证" if r["group"] in val else "训练"
    return n


def scan(v, folder, progress, stop):
    from kohakumoss_data.sources.base import is_image

    if not v["dataset"].strip():
        raise ValueError("请先选取本地图集。")
    root = Path(v["dataset"]).resolve()
    if not root.is_dir():
        raise ValueError("图集目录不存在。")
    pct = int(v["split_pct"])
    if not 1 <= pct <= 40:
        raise ValueError("验证比例允许 1 到 40%。")
    trigger = v["trigger"].strip().lower()
    tag = (
        re.compile(r"(?<![a-z0-9_])" + re.escape(trigger) + r"(?![a-z0-9_])")
        if trigger
        else None
    )
    key = hashlib.sha256(str(root).casefold().encode()).hexdigest()[:24]
    cache = STATE / ("inspect-" + key + ".json")
    old = read(cache)
    files = []
    for parent, dirs, names in os.walk(root):
        stop()
        dirs[:] = sorted(
            d
            for d in dirs
            if not (Path(parent) / d).is_symlink()
            and not getattr(Path(parent) / d, "is_junction", lambda: False)()
        )
        files.extend(
            Path(parent) / name
            for name in sorted(names)
            if is_image(name) and not (Path(parent) / name).is_symlink()
        )
    items = []
    bad = []
    new = {}
    changed = []
    annotations = 0
    modified = 0
    reused = 0
    for i, p in enumerate(files):
        if i % 12 == 0:
            stop()
            progress(f"检查本地素材 · {i} / {len(files)}")
        file = p.relative_to(root).as_posix()
        try:
            sha = digest(p)
            prev = old.get(file, {})
            stamp = [p.stat().st_size, p.stat().st_mtime_ns]
            if prev.get("sha") == sha:
                feat = prev["features"]
                reused += 1
            else:
                feat = pixels(p)
                if stamp == prev.get("stamp"):
                    changed.append(file)
            cap, tags = caption(p, v["txt_as"])
            meta = {f.suffix: digest(f) for f in sidecars(p)}
            if prev and prev["sha"] != sha:
                modified += 1
            if "side" in prev and meta != prev["side"]:
                annotations += 1
            new[file] = dict(sha=sha, features=feat, stamp=stamp, side=meta)
            text = " ".join([cap, ", ".join(tags)]).strip().lower()
            words = (
                set(tags)
                if tags
                else {
                    s
                    for s in re.findall(
                        r"[a-z][a-z0-9_-]{2,}|[\u4e00-\u9fff]{2,6}", text
                    )
                    if s not in STOP
                }
            )
            missing = not (
                cap.strip()
                if v["caption"] == "nl"
                else tags
                if v["caption"] == "tags"
                else cap.strip() or tags
            )
            items.append(
                dict(
                    **feat,
                    file=file,
                    sha=sha,
                    side=meta,
                    missing=missing,
                    words=sorted(words),
                    text=text[:5000],
                    trigger=bool(tag.search(text)) if tag else None,
                )
            )
        except Exception as err:
            bad.append(dict(file=file, error=str(err)[:100]))
    if not items:
        raise ValueError("没有可读取的图像与标注。" + (bad[0]["error"] if bad else ""))
    stop()
    progress("比较近似内容、色彩和构图")
    ids = group_images(items)
    groups = clusters(items, ids)
    nval = partition(items, ids, pct)
    stats = Counter()
    words = Counter()
    evidence = {}
    for r in items:
        flags = []
        if "dup" in r:
            flags.append("重复")
        if "near" in r:
            flags.append("近似")
        if r["sharp"] < 80:
            flags.append("低细节")
        if min(r["w"], r["h"]) < 512:
            flags.append("小图")
        if r["missing"]:
            flags.append("缺标注")
        if r["trigger"] is False:
            flags.append("缺触发词")
        r["flags"] = flags
        if "dup" not in r:
            words.update(r["words"])
            stats.update([r["ratio"], *flags])
    for group, patterns in PARTS.items():
        evidence[group] = {}
        for name, pattern in patterns.items():
            found = re.compile(
                "|".join(
                    (r"\b" + s + r"\b") if s.isascii() else s
                    for s in pattern.split("|")
                )
            )
            evidence[group][name] = sum(
                bool(found.search(items[i]["text"].replace("_", " "))) for i in ids
            )
    n = len(ids)
    tips = []
    for group, ev in evidence.items():
        label = max(ev, key=ev.get)
        if ev[label] >= n * 0.65:
            tips.append(
                f"{group}集中在「{label}」({ev[label]}/{n})，可优先寻找其他{group}的素材。"
            )
        elif ev[label] == 0:
            tips.append(f"标注缺少{group}线索，可抽查原图并补充对应描述。")
    if max(g["n"] for g in groups) >= n * 0.75 and n >= 8:
        tips.append("超过四分之三的图片集中在同一色调组，可补充其他光线和配色。")
    if stats["缺标注"]:
        tips.append(f"有 {stats['缺标注']} 张缺少当前模板可用的标注。")
    if tag and stats["缺触发词"]:
        tips.append(
            f"有 {stats['缺触发词']} 张未找到指定触发词，请核对拼写与标注覆盖。"
        )
    if stats["近似"]:
        tips.append("近似图已划入相同分组，拆分时会留在同一侧。")
    if changed:
        tips.append("发现同尺寸、同时间戳的文件内容变化，请更换训练缓存目录再补全。")
    hits = [i for i in ids if items[i]["trigger"]]
    associated = Counter(t for i in hits for t in items[i]["words"] if t != trigger)
    view = dict(
        type="inspectData",
        txt_as=v["txt_as"],
        caption=v["caption"],
        split_pct=pct,
        id=folder.name,
        root=str(root),
        trigger=trigger,
        n=len(items),
        unique=n,
        invalid=len(bad),
        bad=bad[:10],
        duplicates=len(items) - n,
        validation=nval,
        train=n - nval,
        stats=dict(stats),
        top=words.most_common(25),
        tips=tips,
        evidence=evidence,
        groups=groups,
        reused=reused,
        changed=len(changed),
        delta=dict(
            new=len(new.keys() - old.keys()),
            removed=len(old.keys() - new.keys()),
            modified=modified,
            annotations=annotations,
        ),
        triggerHits=len(hits),
        bound=[
            (s, count)
            for s, count in associated.most_common(30)
            if count >= max(3, len(hits) * 0.8)
        ][:8],
    )
    write(folder / "inventory.json", dict(root=str(root), items=items, bad=bad))
    write(cache, new)
    return view


def inventory(req):
    slug = str(req.get("scan", ""))
    if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}", slug):
        raise ValueError("请重新扫描。")
    data = read(STATE / slug / "inventory.json")
    if not data:
        raise ValueError("扫描记录不存在。")
    return Path(data["root"]).resolve(), data["items"]


def chosen(r, req):
    query = req.get("query", "").strip().lower()
    filt = req.get("filter", "")
    if (
        filt
        and filt not in r["flags"]
        and filt not in (r["ratio"], r["split"], "c" + str(r["cluster"]))
    ):
        return False
    return not query or query in r["file"].lower() or query in r["text"]


def verified(root, r):
    p = (root / r["file"]).resolve()
    if not p.is_relative_to(root) or digest(p) != r["sha"]:
        raise ValueError("原图已变更，请重扫。")
    return p


def page(req):
    from PIL import Image, ImageOps

    root, items = inventory(req)
    group = req.get("group")
    ids = [
        i
        for i, r in enumerate(items)
        if (r["group"] == group if group is not None else chosen(r, req))
    ]
    offset = max(0, int(req.get("offset", 0)))
    result = []
    for i in ids[offset : offset + 12]:
        r = items[i]
        row = {
            k: r[k]
            for k in [
                "file",
                "w",
                "h",
                "ratio",
                "sharp",
                "center",
                "flags",
                "split",
                "cluster",
                "group",
            ]
        }
        row.update(id=i, caption=r["text"][:340])
        try:
            with Image.open(verified(root, r)) as raw:
                thumb = ImageOps.exif_transpose(raw).convert("RGB")
                thumb.thumbnail((320, 220))
                b = BytesIO()
                thumb.save(b, format="JPEG", quality=79)
                row["thumb"] = base64.b64encode(b.getvalue()).decode()
        except Exception:
            row["thumb"] = ""
        result.append(row)
    return dict(count=len(ids), rows=result)


def split(req, progress, stop):
    root, items = inventory(req)
    to = Path(req["destination"]).resolve()
    if not to.is_dir() or to.is_relative_to(root):
        raise ValueError("请选择图集以外的现有父目录。")
    subset = req.get("subset", False)
    eligible = [r for r in items if not subset or chosen(r, req)]
    if subset:
        seen = set()
        selected = []
        for row in eligible:
            if row["sha"] not in seen:
                seen.add(row["sha"])
                selected.append(row)
        eligible = selected
    else:
        eligible = [r for r in eligible if r["split"] != "重复"]
    if not eligible:
        raise ValueError("没有可复制的素材。")
    target = to / ("Kohaku-" + uuid.uuid4().hex[:10])
    target.mkdir()
    (target / "未完成.txt").write_text("复制未完成，请勿用于训练。", encoding="utf-8")
    counts = Counter()
    for i, r in enumerate(eligible):
        stop()
        if i % 12 == 0:
            progress(f"复制独立图集 · {i} / {len(eligible)}")
        src = verified(root, r)
        sides = sidecars(src)
        if (
            any(p.is_symlink() for p in sides)
            or {f.suffix: digest(f) for f in sides} != r["side"]
        ):
            raise ValueError("标注已变更，请重新扫描。")
        kind = "selected" if subset else "val" if r["split"] == "验证" else "train"
        path = target / kind / r["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        for origin, dest, expected in [(src, path, r["sha"])] + [
            (s, path.with_suffix(s.suffix), r["side"][s.suffix]) for s in sides
        ]:
            if dest.exists():
                if digest(dest) != expected:
                    raise ValueError("发现同名冲突。")
                continue
            with origin.open("rb") as a, dest.open("xb") as b:
                shutil.copyfileobj(a, b)
            if digest(dest) != expected:
                raise ValueError("复制校验失败。")
        counts[kind] += 1
    write(target / "summary.json", dict(counts=counts))
    (target / "未完成.txt").unlink()
    return dict(type="splitData", path=str(target), counts=counts)
