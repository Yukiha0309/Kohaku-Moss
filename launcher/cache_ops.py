"""Use the trainer's actual key generation. Read old caches without opening writers."""

import gc
import os
import shutil
import sqlite3
import tempfile
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from core import ROOT


def index_status(path):
    from kohakumoss_data.catalog.vault import is_catalog_vault

    if not path.exists():
        return "absent"
    if path.is_symlink() or not path.is_file():
        raise ValueError("请选择本地普通索引文件。")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        tables = {
            x[0]
            for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        db.close()
    if "kvault_col_format" not in tables:
        if {"col_meta", "col_chunks", "kohakuvault_meta"} <= tables:
            return "legacy"
        raise ValueError("无法识别索引格式，请指定新的缓存目录。")
    try:
        return "current" if is_catalog_vault(str(path)) else "legacy"
    except Exception as err:
        if "no such table" in str(err):
            return "legacy"
        raise


def replace_index(old, fresh):
    from kohakumoss_data.scan import lock

    old.parent.mkdir(parents=True, exist_ok=True)
    if not lock.acquire(str(old)):
        raise ValueError("图集索引正被使用。")
    try:
        wal = Path(str(old) + "-wal")
        if (
            old.is_file()
            and not old.is_symlink()
            and wal.exists()
            and not wal.stat().st_size
        ):
            # A previous read-only SQLite connection may leave empty WAL sidecars.
            con = sqlite3.connect(
                old.resolve().as_uri() + "?mode=rw", uri=True, timeout=0
            )
            try:
                con.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
            finally:
                con.close()
        if old.is_symlink() or any(
            Path(str(old) + s).exists() for s in ("-wal", "-shm", "-journal")
        ):
            raise ValueError("索引仍有活动的数据库文件，请先关闭其他数据进程。")
        bak = old.parent / ("backup-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        bak.mkdir()
        targets = [old, Path(str(old) + ".ready")]
        for p in targets:
            if p.is_file():
                shutil.copy2(p, bak / p.name)
        replaced = []
        try:
            for p in targets:
                os.replace(fresh / p.name, p)
                replaced.append(p)
            if index_status(old) != "current" or not lock.read_ready(str(old)):
                raise ValueError("新索引校验失败。")
        except BaseException:
            for p in replaced:
                if (bak / p.name).exists():
                    os.replace(bak / p.name, p)
                else:
                    p.unlink(missing_ok=True)
            raise
        return str(bak)
    finally:
        lock.release(str(old))


def inspect(cfg, stage, action, progress, check=lambda: None):
    import kohakuvault as kv
    import torch

    from kohakumoss.cli.config.validate import TRAIN, script_defaults
    from kohakumoss.training.build.model import data_knobs
    from kohakumoss_data.cache.build import caption_set, latent_items
    from kohakumoss_data.cache.store import TensorStore, decode_tensor, shard_paths
    from kohakumoss_data.config import DataConfig
    from kohakumoss_data.dataset import MossDataset, build_source, source_kwargs
    from kohakumoss_data.format.catalog import write_catalog
    from kohakumoss_data.scan.paths import scan_path
    from kohakumoss_data.scan.runner import scan_catalog

    if cfg["LATENT_CACHE"] != "offline" or cfg["TEXT_CACHE"] != "offline":
        raise ValueError("缓存核验和短训需要离线缓存，请在训练配置中选择 offline。")
    k = data_knobs({**script_defaults(ROOT, TRAIN), **cfg}, torch.device("cuda:0"))
    entry = k["DATASETS"][0]
    cache = Path(k["CACHE_DIR"])
    old = Path(scan_path(str(cache), source_kwargs(entry)))
    state = index_status(old)
    progress("正在读取图集并核对编码参数")
    sample = action in ("smoke", "tune", "calibration")
    stage.mkdir(exist_ok=True, parents=True)
    if action == "migrate":
        if state == "current":
            raise ValueError("图集索引已是当前格式，无需迁移。")
        old.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=old.parent, ignore_cleanup_errors=True
        ) as td:
            fresh = Path(td) / old.name
            cat = scan_catalog(
                build_source(entry), str(fresh), workers=1, kind="folder"
            )
            n = int(cat.live.sum())
            if not n:
                raise ValueError("空图集，原索引未变动。")
            del cat
            gc.collect()
            test = scan_catalog(
                build_source(entry), str(fresh), workers=1, kind="folder"
            )
            if int(test.live.sum()) != n or test.counts.probes:
                raise ValueError("二次扫描结果变动，请重试。")
            del test
            gc.collect()
            wal = Path(str(fresh) + "-wal")
            if wal.exists() and wal.stat().st_size:
                raise ValueError("新索引尚未写完。")
            backup = replace_index(old, Path(td))
            return dict(index="current", images=n, backup=backup)
    if state == "legacy" and action in ("fill", "train"):
        raise ValueError("发现旧图集索引，请先到缓存管理中备份并迁移。")
    if state == "current":
        # Preserve row IDs and caption RNG even after additions/deletions.
        from kohakumoss_data.scan import lock

        if lock.held(str(old)):
            raise ValueError("索引正在被其他任务更新。")
        snapshot = stage / "catalog" / old.name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with ExitStack() as s:
            src = sqlite3.connect(old.resolve().as_uri() + "?mode=ro", uri=True)
            s.callback(src.close)
            dst = sqlite3.connect(snapshot)
            s.callback(dst.close)
            src.backup(dst)
    # The catalog and planner are private to this check. No database is created in the input tree.
    temp_cfg = DataConfig.from_knobs(
        dict(
            k,
            CACHE_DIR=str(stage),
            DATA_SCAN_WORKERS=1,
            TEXT_CACHE="off",
            TOKEN_BUDGET="estimate",
            LATENT_CACHE="offline",
        )
    )
    ds = MossDataset(temp_cfg)
    live = ds.catalog.live_ids().tolist()
    if not live:
        raise ValueError("图集中没有可用图像。")
    if sample:
        subset = stage / "subset.db"
        selected = live[:16]
        if action == "calibration" and len(live) > 16:
            selected = [live[round(i * (len(live) - 1) / 15)] for i in range(16)]
        write_catalog(str(subset), [ds.catalog[i] for i in selected])
        entry = dict(entry, catalog=str(subset))
        temp_cfg.datasets = [entry]
        ds = MossDataset(temp_cfg)
    result = dict(
        images=len(live),
        subset=int(ds.catalog.live.sum()),
        index=state,
        specs=[k["LATENT_ENCODER_SPEC"], k["TEXT_ENCODER_SPEC"]],
    )
    import hashlib

    stamp = hashlib.sha256()
    for kind, label in [("latents", "图像"), ("text", "文本")]:
        progress("逐条核验" + label + "缓存")
        if kind == "latents":
            keys = list(
                dict.fromkeys(
                    ds.latents.key(ds.catalog[x.row_id], x) for x in latent_items(ds)
                )
            )
        else:
            keys = [ds.texts.key(c) for c in caption_set(ds)]
        path = str(cache / (kind + ".db"))
        files = [p for p in [path, *shard_paths(path)] if os.path.isfile(p)]
        dest = TensorStore(str(stage / (kind + ".db"))) if sample else None
        hits = bad = 0
        with ExitStack() as stack:
            readers = [stack.enter_context(kv.KVault(p, read_only=True)) for p in files]
            for i, key in enumerate(keys):
                if i % 50 == 0:
                    check()
                vault = next((b for b in readers if b.exists("t:" + key)), None)
                if vault is None:
                    continue
                raw = vault.get("t:" + key)
                try:
                    arr = decode_tensor(raw)
                    if arr.ndim < 1 or not arr.numel():
                        raise ValueError("empty")
                except Exception:
                    bad += 1
                    continue
                if dest:
                    stamp.update(raw)
                    dest.vault["t:" + key] = raw
                    dest.vault["m:" + key] = str(arr.shape[0]).encode("ascii")
                hits += 1
        if dest and hits:
            dest.write_index()
            dest.flush()
            del dest
        result[kind] = dict(
            hits=hits,
            total=len(keys),
            bad=bad,
            missing=len(keys) - hits - bad,
            size=sum(Path(p).stat().st_size for p in files),
        )
    if sample:
        result["workload"] = stamp.hexdigest()[:24]
        cfg.update(CACHE_DIR=str(stage), DATASETS=[entry])
    return result
