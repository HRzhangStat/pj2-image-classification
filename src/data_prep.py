#!/usr/bin/env python3
"""包 1 · 数据与校验：把两个数据集整理成统一的 manifest.json，并校验数据质量。

输入
    data/raw/food-101-coursework-6classes/   6 类 Food-101（images/ + meta/train.json、test.json）
    data/raw/imagenette2-320/                Imagenette（train/、val/，wnid 目录）

输出
    data/manifest.json                完整清单（字段见 README）
    data/manifest.sample.json         每类每划分 3 条，便于接口调试，可入库
    outputs/figures/data_samples.png  每类抽样缩略图（检查标签用）

校验内容
    1. Food-101：meta/train.json、test.json 与磁盘图片一一对应；类别、数量符合约定
    2. Imagenette：train/、val/ 的 wnid 目录映射为可读类名；类别、数量符合约定
    3. 全量解码每张图片，发现损坏/非图片文件
    4. 异常处理：扩展名大小写不一致、重复图片名、路径含空格、未登记的额外文件
    5. train/test 不得重叠

用法
    python src/data_prep.py                 # 校验 + 生成 manifest + 统计 + 图
    python src/data_prep.py --check-only    # 只校验（raw 数据 + 已有 manifest），不写文件
    python src/data_prep.py --no-verify     # 跳过逐张解码（只做路径/数量检查）
    python src/data_prep.py --no-hash       # 跳过错重 MD5
    python src/data_prep.py --no-figures    # 跳过画图
    python src/data_prep.py --strict        # 警告也算失败（CI 用）
    python src/data_prep.py --allow-incomplete  # 损坏/缺图只告警并继续
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FOOD_ROOT = RAW / "food-101-coursework-6classes"
IMAGENETTE_ROOT = RAW / "imagenette2-320"

DEFAULT_MANIFEST = ROOT / "data" / "manifest.json"
DEFAULT_SAMPLE = ROOT / "data" / "manifest.sample.json"
DEFAULT_FIGURE = ROOT / "outputs" / "figures" / "data_samples.png"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# ImageNet wnid → 可读类名（Imagenette 官方 10 类）
WNID_TO_NAME = {
    "n01440764": "tench",
    "n02102040": "English springer",
    "n02979186": "cassette player",
    "n03000684": "chain saw",
    "n03028079": "church",
    "n03394916": "French horn",
    "n03417042": "garbage truck",
    "n03425413": "gas pump",
    "n03445777": "golf ball",
    "n03888257": "parachute",
}

# 课程约定（README）：Food-101 6 类，每类 750/250；Imagenette 10 类，9469/3925
FOOD_CLASSES = ("sushi", "tacos", "takoyaki", "tiramisu", "tuna_tartare", "waffles")
FOOD_EXPECTED = {"train": 750, "test": 250}
IMAGENETTE_EXPECTED = {"train": 9469, "test": 3925}


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #
def _rel(path: Path) -> str:
    """仓库根目录下的 posix 相对路径（manifest 约定）。

    路径在仓库外时退回 ``os.path.relpath``（不抛异常），便于 --out 指向临时目录。
    """
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        try:
            return os.path.relpath(path, ROOT).replace("\\", "/")
        except ValueError:  # Windows 上跨盘符
            return str(path)


def _read_json(path: Path):
    # utf-8-sig：兼容 Windows 工具生成的带 BOM 的 JSON
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _index_images(directory: Path):
    """扫描目录，返回 (小写 stem -> 路径, 扩展名分布, 非图片文件, 重复 stem)。

    小写 stem 索引让 ``100332``、``100332.jpg`` 两种写法都能命中，
    同时兼容扩展名大小写不一致（.jpg / .JPG / .jpeg）。
    """
    by_stem: dict[str, Path] = {}
    dup: list[str] = []
    exts: Counter = Counter()
    non_image: list[Path] = []
    if not directory.is_dir():
        return by_stem, exts, non_image, dup
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in IMAGE_EXTS:
            non_image.append(path)
            continue
        exts[suffix] += 1
        key = path.stem.lower()
        if key in by_stem:
            dup.append(f"{directory.name}/{path.stem}")
        else:
            by_stem[key] = path
    return by_stem, exts, non_image, dup


def _entry_stem(entry: str) -> str | None:
    """从 meta 记录中取出文件名 stem：``sushi/100332`` / ``100332.jpg`` → ``100332``。"""
    if not isinstance(entry, str) or not entry.strip():
        return None
    rel = PurePosixPath(entry.strip().replace("\\", "/"))
    if rel.suffix.lower() in IMAGE_EXTS:
        return rel.stem
    return rel.name


def _decode_dims(path: Path):
    """解码图片，返回 (ok, width, height, error)。用 imdecode 兼容中文路径。"""
    import cv2

    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return False, 0, 0, "解码失败"
        h, w = img.shape[:2]
        if w < 8 or h < 8:
            return False, 0, 0, f"尺寸异常 {w}x{h}"
        return True, int(w), int(h), ""
    except Exception as exc:  # noqa: BLE001
        return False, 0, 0, f"{type(exc).__name__}: {exc}"


def _verify_all(rel_paths: list[str], workers: int, label: str):
    """并行解码校验，返回 (rel_path -> (ok,w,h,err), 损坏列表)。"""
    if not rel_paths:
        return {}, []
    t0 = time.time()
    out: dict[str, tuple] = {}
    corrupt = []
    paths = [ROOT / p for p in rel_paths]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (rel, (ok, w, h, err)) in enumerate(
                zip(rel_paths, ex.map(_decode_dims, paths)), 1):
            out[rel] = (ok, w, h, err)
            if not ok:
                corrupt.append({"path": rel, "error": err})
            if i % 2000 == 0 or i == len(rel_paths):
                print(f"  校验 {label}: {i}/{len(rel_paths)}  ({time.time() - t0:.0f}s)",
                      flush=True)
    return out, corrupt


def _dim_stats(values: list[int]) -> dict:
    if not values:
        return {}
    a = np.asarray(values, dtype=np.float64)
    return {
        "min": int(a.min()),
        "p25": round(float(np.percentile(a, 25)), 1),
        "median": round(float(np.median(a)), 1),
        "p75": round(float(np.percentile(a, 75)), 1),
        "p95": round(float(np.percentile(a, 95)), 1),
        "max": int(a.max()),
        "mean": round(float(a.mean()), 2),
    }


def _size_buckets(values: list[int]) -> dict:
    """短边分桶，半开区间 [a, b)。"""
    labels = ["<200", "200-320", "320-500", "500-800", "≥800"]
    edges = [0, 200, 320, 500, 800, float("inf")]
    buckets = {name: 0 for name in labels}
    for v in values:
        for i, name in enumerate(labels):
            if edges[i] <= v < edges[i + 1]:
                buckets[name] += 1
                break
    return buckets


def _split_stats(items: list[dict], dims: dict[str, tuple]) -> dict:
    """汇总一个划分：每类数量、尺寸、扩展名、文件大小。"""
    per_class = Counter(it["label"] for it in items)
    widths, heights, shorts = [], [], []
    exts: Counter = Counter()
    total_bytes = 0
    for it in items:
        path = ROOT / it["path"]
        ok, w, h, _ = dims.get(it["path"], (False, 0, 0, "未校验"))
        if ok:
            widths.append(w)
            heights.append(h)
            shorts.append(min(w, h))
        exts[path.suffix] += 1
        try:
            total_bytes += path.stat().st_size
        except OSError:
            pass
    return {
        "n": len(items),
        "per_class": dict(sorted(per_class.items())),
        "width": _dim_stats(widths),
        "height": _dim_stats(heights),
        "short_side": _dim_stats(shorts),
        "short_side_buckets": _size_buckets(shorts),
        "exts": dict(sorted(exts.items())),
        "total_mb": round(total_bytes / 1_000_000, 2),
    }


def _check(name: str, ok: bool, detail: str, warn_only: bool = False) -> dict:
    if ok:
        return {"name": name, "status": "pass", "detail": detail}
    return {"name": name, "status": "warn" if warn_only else "fail", "detail": detail}


def _hash_file(path: Path) -> str:
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def content_duplicate_checks(dataset: str, data: dict, workers: int) -> list[dict]:
    """内容级查重：train/test 之间不允许同一张图（改文件名也算），同划分内重复只告警。"""
    checks: list[dict] = []
    paths = {split: [ROOT / it["path"] for it in data[split]] for split in ("train", "test")}
    hashes: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for split in ("train", "test"):
            for rel, h in zip([it["path"] for it in data[split]],
                              ex.map(_hash_file, paths[split])):
                hashes.setdefault(h, []).append(f"{split}:{rel}")
    cross = [v for v in hashes.values() if len({s.split(":", 1)[0] for s in v}) > 1]
    within = [v for v in hashes.values()
              if len(v) > 1 and len({s.split(":", 1)[0] for s in v}) == 1]
    checks.append(_check("train/test 无重复内容", not cross,
                         f"{len(cross)} 组图片内容相同（含跨划分）"))
    checks.append(_check("同一划分内无重复内容", not within,
                         f"{len(within)} 组重复内容", warn_only=True))
    return checks


# --------------------------------------------------------------------------- #
# Food-101
# --------------------------------------------------------------------------- #
def collect_food(verify: bool, workers: int, soft: bool = False):
    """读取 Food-101 的 meta + 磁盘文件，返回 (datasets dict, report dict)。"""
    root = FOOD_ROOT
    images_dir = root / "images" if (root / "images").is_dir() else root
    meta_dir = root / "meta"
    anomalies: dict[str, list] = {
        "missing": [], "corrupt": [], "duplicate_stem": [], "non_jpg": [],
        "path_with_space": [], "extra_files": [], "duplicate_record": [],
        "split_overlap": [], "unknown_class_dir": [],
    }
    checks: list[dict] = []

    if not images_dir.is_dir():
        return None, {"checks": [_check("Food-101 目录", False, f"找不到 {images_dir}")],
                      "anomalies": anomalies}

    metas = {}
    for split in ("train", "test"):
        p = meta_dir / f"{split}.json"
        if not p.is_file():
            return None, {"checks": [
                _check(f"Food-101 meta/{split}.json", False, f"找不到 {p}")],
            "anomalies": anomalies}
        try:
            data = _read_json(p)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return None, {"checks": [
                _check(f"Food-101 meta/{split}.json", False, f"JSON 解析失败: {exc}")],
            "anomalies": anomalies}
        if not isinstance(data, dict) or not data:
            return None, {"checks": [
                _check(f"Food-101 meta/{split}.json", False,
                       "不是 类别 -> 图片列表 的 JSON 对象")],
            "anomalies": anomalies}
        metas[split] = data

    classes = sorted(set(metas["train"]) | set(metas["test"]))
    checks.append(_check(
        "类别为约定的 6 类", set(classes) == set(FOOD_CLASSES),
        f"实际 {classes}，期望 {list(FOOD_CLASSES)}"))

    # 每个类别只扫描一次目录，之后按 stem 查表（兼容官方 meta 写法）
    indexes = {label: _index_images(images_dir / label) for label in classes}
    for label in classes:
        _, _, non_image, _ = indexes[label]
        for p in non_image:
            anomalies["extra_files"].append(_rel(p))
    for child in sorted(images_dir.iterdir()):
        if not child.is_dir() or child.name in classes:
            continue
        has_image = any(p.is_file() and p.suffix.lower() in IMAGE_EXTS
                        for p in child.iterdir())
        if has_image:
            anomalies["unknown_class_dir"].append(child.name)
    checks.append(_check("无 meta 之外的类别目录", not anomalies["unknown_class_dir"],
                         f"{len(anomalies['unknown_class_dir'])} 个未知类别目录",
                         warn_only=True))

    datasets: dict = {"classes": classes, "train": [], "test": []}
    for split in ("train", "test"):
        seen_records: set[str] = set()
        for label in classes:
            entries = metas[split].get(label, [])
            if not isinstance(entries, list):
                checks.append(_check(f"{split}/{label} 记录", False, "不是列表"))
                continue
            index = indexes[label][0]
            for entry in entries:
                key = f"{label}/{entry}"
                if key in seen_records:
                    anomalies["duplicate_record"].append(key)
                seen_records.add(key)
                stem = _entry_stem(entry)
                if stem is None:
                    anomalies["missing"].append(f"{split}:{key} (空/非字符串记录)")
                    continue
                path = index.get(stem.lower())
                if path is None:
                    anomalies["missing"].append(f"{split}:{key} (磁盘上找不到)")
                    continue
                rel = _rel(path)
                if " " in rel:
                    anomalies["path_with_space"].append(rel)
                if path.suffix.lower() != ".jpg":
                    anomalies["non_jpg"].append(rel)
                datasets[split].append({"path": rel, "label": label})

        # 同一划分内重复登记：保留首次出现
        uniq: dict[str, dict] = {}
        for it in datasets[split]:
            if it["path"] in uniq:
                anomalies["duplicate_record"].append(it["path"])
            else:
                uniq[it["path"]] = it
        datasets[split] = list(uniq.values())

    tr_paths = {it["path"] for it in datasets["train"]}
    te_paths = {it["path"] for it in datasets["test"]}
    overlap = tr_paths & te_paths
    if overlap:
        anomalies["split_overlap"] = sorted(overlap)[:50]
    checks.append(_check("train/test 无重叠", not overlap,
                         f"{len(overlap)} 张图片同时出现在两个划分"))
    checks.append(_check("meta 记录全部命中磁盘", not anomalies["missing"],
                         f"{len(anomalies['missing'])} 条记录找不到对应图片"))

    # 磁盘上有、meta 里没有的文件
    referenced = {ROOT / p for p in tr_paths | te_paths}
    for label in classes:
        cdir = images_dir / label
        if not cdir.is_dir():
            checks.append(_check(f"{label} 目录", False, f"找不到 {cdir}"))
            continue
        _, _, non_image, dup = indexes[label]
        anomalies["duplicate_stem"] += dup
        for p in sorted(cdir.iterdir()):
            if p.is_file() and p not in referenced:
                entry = _rel(p)
                if entry not in anomalies["extra_files"]:
                    anomalies["extra_files"].append(entry)
    checks.append(_check("无未登记文件", not anomalies["extra_files"],
                         f"{len(anomalies['extra_files'])} 个文件未出现在 meta 中",
                         warn_only=True))
    checks.append(_check("图片名唯一", not anomalies["duplicate_stem"],
                         f"{len(anomalies['duplicate_stem'])} 个重复 stem",
                         warn_only=True))
    checks.append(_check("同一划分无重复登记", not anomalies["duplicate_record"],
                         f"{len(anomalies['duplicate_record'])} 条重复记录",
                         warn_only=True))
    checks.append(_check("扩展名统一为 .jpg", not anomalies["non_jpg"],
                         f"{len(anomalies['non_jpg'])} 张不是 .jpg", warn_only=True))
    checks.append(_check("路径不含空格", not anomalies["path_with_space"],
                         f"{len(anomalies['path_with_space'])} 条路径含空格",
                         warn_only=True))

    # 全量解码（损坏图片从 manifest 剔除，避免下游崩溃）
    dims: dict[str, tuple] = {}
    if verify:
        all_paths = sorted(tr_paths | te_paths)
        dims, corrupt = _verify_all(all_paths, workers, "Food-101")
        anomalies["corrupt"] = corrupt
        checks.append(_check("图片可解码", not corrupt, f"{len(corrupt)} 张无法解码",
                            warn_only=soft))
        if corrupt:
            bad = {c["path"] for c in corrupt}
            for split in ("train", "test"):
                datasets[split] = [it for it in datasets[split] if it["path"] not in bad]
    else:
        checks.append(_check("图片可解码", True, "跳过（--no-verify）", warn_only=True))

    # 数量校验：默认按要求数量失败；--allow-incomplete 时才降级为告警
    for split in ("train", "test"):
        expect = FOOD_EXPECTED[split]
        counts = Counter(it["label"] for it in datasets[split])
        bad = {c: counts.get(c, 0) for c in classes if counts.get(c, 0) != expect}
        checks.append(_check(
            f"{split} 每类 {expect} 张", not bad,
            f"实际 {dict(sorted(counts.items()))}", warn_only=soft))
        empty = [c for c in classes if counts.get(c, 0) == 0]
        checks.append(_check(f"{split} 每类非空", not empty, f"空类别 {empty}"))
    checks.append(_check(
        "总数 4500/1500",
        len(datasets["train"]) == 4500 and len(datasets["test"]) == 1500,
        f"train={len(datasets['train'])}, test={len(datasets['test'])}", warn_only=soft))

    # 官方 Food-101 图片最长边不超过 512
    longs = [max(dims[it["path"]][1], dims[it["path"]][2])
             for it in datasets["train"] + datasets["test"]
             if dims.get(it["path"], (False,))[0]]
    if longs:
        checks.append(_check("最长边 ≤512（官方重采样）", max(longs) <= 512,
                             f"最大 {max(longs)}", warn_only=True))

    order = {c: i for i, c in enumerate(classes)}
    for split in ("train", "test"):
        datasets[split].sort(key=lambda it: (order.get(it["label"], 999), it["path"]))

    report = {
        "classes": classes,
        "checks": checks,
        "anomalies": {k: v for k, v in anomalies.items() if v},
        "splits": {split: _split_stats(datasets[split], dims)
                   for split in ("train", "test")},
        "meta_format": "class-prefixed stems 或裸文件名均可",
    }
    return datasets, report


# --------------------------------------------------------------------------- #
# Imagenette
# --------------------------------------------------------------------------- #
def collect_imagenette(verify: bool, workers: int, soft: bool = False):
    root = IMAGENETTE_ROOT
    anomalies: dict[str, list] = {
        "missing": [], "corrupt": [], "non_image": [], "unknown_dir": [],
        "path_with_space": [], "non_jpeg": [], "extra_files": [],
        "duplicate_stem": [],
    }
    checks: list[dict] = []
    if not root.is_dir():
        return None, {"checks": [_check("Imagenette 目录", False, f"找不到 {root}")],
                      "anomalies": anomalies}

    dirs = {"train": root / "train", "test": root / "val"}
    for split, d in dirs.items():
        checks.append(_check(f"{split} 目录", d.is_dir(), str(_rel(d)) if d.exists() else str(d)))
    if not all(d.is_dir() for d in dirs.values()):
        return None, {"checks": checks, "anomalies": anomalies}

    classes = sorted(WNID_TO_NAME.values())
    checks.append(_check("wnid 映射", len(set(WNID_TO_NAME.values())) == 10,
                         f"{len(WNID_TO_NAME)} 个 wnid -> 10 个类名"))

    datasets: dict = {"classes": classes, "train": [], "test": []}
    exts_all: Counter = Counter()
    for split, d in dirs.items():
        seen: set[str] = set()
        for wnid in sorted(WNID_TO_NAME):
            cdir = d / wnid
            if not cdir.is_dir():
                anomalies["missing"].append(f"{split}/{wnid}")
                continue
            label = WNID_TO_NAME[wnid]
            index, exts, non_image, dup = _index_images(cdir)
            exts_all.update(exts)
            anomalies["duplicate_stem"] += dup
            for p in non_image:
                anomalies["non_image"].append(_rel(p))
            for path in sorted(index.values()):
                rel = _rel(path)
                if rel in seen:
                    anomalies["missing"].append(f"重复记录 {rel}")
                    continue
                seen.add(rel)
                if " " in rel:
                    anomalies["path_with_space"].append(rel)
                if path.suffix.lower() not in {".jpeg", ".jpg"}:
                    anomalies["non_jpeg"].append(rel)
                datasets[split].append({"path": rel, "label": label})
        # split 根目录下只允许 wnid 类别目录
        for child in sorted(d.iterdir()):
            if child.is_dir():
                if child.name not in WNID_TO_NAME:
                    anomalies["unknown_dir"].append(f"{split}/{child.name}")
            else:
                anomalies["extra_files"].append(_rel(child))
    # 官方压缩包自带的说明文件不算杂散文件
    known_root_files = {"noisy_imagenette.csv"}
    for p in sorted(root.iterdir()):
        if p.is_file() and p.name not in known_root_files:
            anomalies["extra_files"].append(_rel(p))

    checks.append(_check("无未知类别目录", not anomalies["unknown_dir"],
                         f"{len(anomalies['unknown_dir'])} 个未知目录", warn_only=True))
    checks.append(_check("wnid 目录齐全", not anomalies["missing"],
                         f"{len(anomalies['missing'])} 个 wnid 目录缺失"))
    checks.append(_check("无非图片文件", not anomalies["non_image"],
                         f"{len(anomalies['non_image'])} 个非图片文件", warn_only=True))
    checks.append(_check("扩展名为 JPEG", not anomalies["non_jpeg"],
                         f"{len(anomalies['non_jpeg'])} 张不是 JPEG", warn_only=True))
    checks.append(_check("路径不含空格", not anomalies["path_with_space"],
                         f"{len(anomalies['path_with_space'])} 条路径含空格",
                         warn_only=True))
    checks.append(_check("无杂散文件", not anomalies["extra_files"],
                         f"{len(anomalies['extra_files'])} 个未登记文件", warn_only=True))
    checks.append(_check("图片名唯一", not anomalies["duplicate_stem"],
                         f"{len(anomalies['duplicate_stem'])} 个重复 stem", warn_only=True))

    dims: dict[str, tuple] = {}
    if verify:
        all_paths = sorted({it["path"] for it in datasets["train"] + datasets["test"]})
        dims, corrupt = _verify_all(all_paths, workers, "Imagenette")
        anomalies["corrupt"] = corrupt
        checks.append(_check("图片可解码", not corrupt, f"{len(corrupt)} 张无法解码",
                             warn_only=soft))
        if corrupt:
            bad = {c["path"] for c in corrupt}
            for split in ("train", "test"):
                datasets[split] = [it for it in datasets[split] if it["path"] not in bad]
    else:
        checks.append(_check("图片可解码", True, "跳过（--no-verify）", warn_only=True))

    # 剔除损坏图片后再统计/检查，避免“类存在但零样本”
    for split in ("train", "test"):
        n = len(datasets[split])
        checks.append(_check(f"{split} 数量 {IMAGENETTE_EXPECTED[split]}",
                             n == IMAGENETTE_EXPECTED[split], f"实际 {n}", warn_only=soft))
        counts = Counter(it["label"] for it in datasets[split])
        empty = [c for c in classes if counts.get(c, 0) == 0]
        checks.append(_check(f"{split} 每类非空", not empty, f"空类别 {empty}"))
    got = {it["label"] for it in datasets["train"]} | {it["label"] for it in datasets["test"]}
    checks.append(_check("10 类齐全", got == set(classes), f"实际 {sorted(got)}"))

    shorts = [min(dims[it["path"]][1], dims[it["path"]][2])
              for split in ("train", "test") for it in datasets[split]
              if dims.get(it["path"], (False,))[0]]
    if shorts:
        ok = sum(1 for s in shorts if s == 320)
        checks.append(_check("短边为 320px", ok == len(shorts),
                             f"{ok}/{len(shorts)} 张短边为 320", warn_only=True))

    # 条目顺序按官方 wnid 顺序（classes 列表仍按字母序），与既有 manifest.sample.json 一致
    label_order = {name: i for i, name in enumerate(WNID_TO_NAME.values())}
    for split in ("train", "test"):
        datasets[split].sort(key=lambda it: (label_order.get(it["label"], 999), it["path"]))

    report = {
        "classes": classes,
        "checks": checks,
        "anomalies": {k: v for k, v in anomalies.items() if v},
        "splits": {split: _split_stats(datasets[split], dims)
                   for split in ("train", "test")},
        "wnid_to_name": dict(WNID_TO_NAME),
        "exts_on_disk": dict(sorted(exts_all.items())),
    }
    return datasets, report


# --------------------------------------------------------------------------- #
# 画图
# --------------------------------------------------------------------------- #
def _sample_cells(datasets: dict, per_class: int) -> list[tuple[str, str]]:
    rng = random.Random(0)
    cells: list[tuple[str, str]] = []
    for ds_name, display in (("food101", "Food-101"), ("imagenette", "Imagenette")):
        if ds_name not in datasets:
            continue
        d = datasets[ds_name]
        for label in d["classes"]:
            items = [it for it in d["train"] if it["label"] == label]
            if not items:
                continue
            for it in rng.sample(items, min(per_class, len(items))):
                cells.append((f"{display} · {label}", it["path"]))
    return cells


def plot_samples(datasets: dict, out: Path, per_class: int = 2, cols: int = 6) -> Path:
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = _sample_cells(datasets, per_class)
    rows = max(1, (len(cells) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.15, rows * 2.15))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, rel) in zip(axes.ravel(), cells):
        path = ROOT / rel
        try:
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("decode failed")
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        except Exception:  # noqa: BLE001
            ax.text(0.5, 0.5, "无法读取", ha="center", va="center")
        ax.set_title(title, fontsize=7.5, pad=2)
    fig.suptitle(f"Data sample check: {per_class} per class, {len(cells)} images", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _print_summary(report: dict) -> None:
    for name, label in (("food101", "Food-101"), ("imagenette", "Imagenette")):
        d = report.get(name)
        if not d or "splits" not in d:
            continue
        print(f"\n[{label}] {len(d.get('classes', []))} 类")
        for split in ("train", "test"):
            s = d["splits"][split]
            pc = s["per_class"]
            print(f"  {split:5s}: {s['n']} 张，{s['total_mb']} MB，"
                  f"每类 {min(pc.values()) if pc else 0}~{max(pc.values()) if pc else 0}，"
                  f"扩展名 {s['exts']}")
            ss = s.get("short_side") or {}
            if ss:
                print(f"          短边 min/中位/max = {ss['min']:.0f}/"
                      f"{ss['median']:.0f}/{ss['max']:.0f}，桶 {s['short_side_buckets']}")
        print("  异常: " + (", ".join(f"{k}={len(v)}" for k, v in d["anomalies"].items())
                            if d["anomalies"] else "无"))


def check_existing_manifest(path: Path, datasets: dict) -> list[dict]:
    """校验已有 manifest：结构、类名、路径存在性、与当前 raw 数据是否一致。"""
    if not path.is_file():
        return [{"name": "已有 manifest", "status": "pass", "detail": "不存在（跳过）"}]
    try:
        data = _read_json(path)
    except Exception as exc:  # noqa: BLE001
        return [_check("manifest 可解析", False, f"{type(exc).__name__}: {exc}")]
    ds = data.get("datasets") if isinstance(data, dict) else None
    if not isinstance(ds, dict):
        return [_check("manifest 结构", False, "缺少 datasets 对象")]
    checks: list[dict] = []
    for key, fresh in datasets.items():
        d = ds.get(key)
        if not isinstance(d, dict):
            checks.append(_check(f"{key} 与当前数据一致", False, "manifest 缺少该数据集"))
            continue
        issues: list[str] = []
        classes = d.get("classes")
        if classes != fresh["classes"]:
            issues.append("classes 与当前数据不一致")
        for split in ("train", "test"):
            items = d.get(split)
            if not isinstance(items, list):
                issues.append(f"{split} 不是列表")
                continue
            got: set[tuple[str, str]] = set()
            missing = 0
            for it in items:
                if not isinstance(it, dict) or not isinstance(it.get("path"), str) \
                        or not isinstance(it.get("label"), str):
                    issues.append(f"{split} 存在非法记录")
                    break
                if it["label"] not in (classes or []):
                    issues.append(f"{split} 有 label 不在 classes 中")
                    break
                if not (ROOT / it["path"]).is_file():
                    missing += 1
                got.add((it["path"], it["label"]))
            if missing:
                issues.append(f"{split} 有 {missing} 条路径不存在")
            expect = {(x["path"], x["label"]) for x in fresh[split]}
            if got != expect:
                issues.append(f"{split} 记录与当前数据不一致（{len(got)} vs {len(expect)}）")
        checks.append(_check(f"{key} 与当前数据一致", not issues,
                             "；".join(issues[:4]) if issues else "与当前数据一致"))
    return checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-only", action="store_true",
                    help="只校验（raw 数据 + 已有 manifest），不写任何文件")
    ap.add_argument("--no-verify", action="store_true", help="跳过逐张解码（快速路径检查）")
    ap.add_argument("--no-hash", action="store_true", help="跳过错重 MD5")
    ap.add_argument("--no-figures", action="store_true", help="不画图")
    ap.add_argument("--strict", action="store_true", help="警告也算失败")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="损坏/数量不足只告警并继续写 manifest（默认直接失败）")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--samples-per-class", type=int, default=2)
    ap.add_argument("--out", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--sample-out", type=Path, default=DEFAULT_SAMPLE)
    ap.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    args = ap.parse_args()

    t0 = time.time()
    verify = not args.no_verify
    soft = args.allow_incomplete
    print(f"== 数据校验（workers={args.workers}, verify={verify}, soft={soft}）")

    food, food_report = collect_food(verify, args.workers, soft)
    img, img_report = collect_imagenette(verify, args.workers, soft)

    report: dict = {}
    checks: list[dict] = []
    datasets: dict = {}
    for key, ds, rep in (("food101", food, food_report),
                         ("imagenette", img, img_report)):
        if ds is not None:
            datasets[key] = ds
        if rep is not None:
            local_checks = rep.pop("checks", [])
            report[key] = rep
            checks += [dict(c, dataset=key) for c in local_checks]

    # 内容级查重（跨划分不得出现同一张图）
    if not args.no_hash:
        for key, ds in datasets.items():
            checks += [dict(c, dataset=key)
                       for c in content_duplicate_checks(key, ds, args.workers)]

    # --check-only 额外校验已有 manifest 是否与当前数据一致
    if args.check_only:
        checks += [dict(c, dataset="manifest")
                   for c in check_existing_manifest(args.out, datasets)]

    report["checks"] = checks
    fails = [c for c in checks if c["status"] == "fail"]
    warns = [c for c in checks if c["status"] == "warn"]

    print("\n== 校验结果")
    for c in checks:
        mark = {"pass": "OK  ", "warn": "WARN", "fail": "FAIL"}[c["status"]]
        print(f"  [{mark}] {c['dataset']}: {c['name']} — {c['detail']}")
    _print_summary(report)

    bad = bool(fails or (args.strict and warns))
    if args.check_only:
        print(f"\n校验{'失败' if bad else '通过'}（未写文件，{time.time() - t0:.0f}s）")
        return 1 if bad else 0

    if bad:
        print(f"\n校验失败：{len(fails)} 项错误、{len(warns)} 项警告；未写入 manifest。")
        if warns and not fails:
            print("（--strict 下警告也算失败；确认数据可用时可加 --allow-incomplete）")
        return 1

    if not datasets:
        print("没有可用数据集，未写入 manifest。")
        return 1

    manifest = {"datasets": {k: {"classes": v["classes"],
                                 "train": v["train"], "test": v["test"]}
                             for k, v in datasets.items()}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {_rel(args.out)} ({args.out.stat().st_size / 1_000_000:.1f} MB)")

    sample = {}
    for k, v in datasets.items():
        entry = {"classes": v["classes"], "train": [], "test": []}
        for split in ("train", "test"):
            seen: Counter = Counter()
            for it in v[split]:
                if seen[it["label"]] < 3:
                    entry[split].append(it)
                    seen[it["label"]] += 1
        sample[k] = entry
    args.sample_out.write_text(
        json.dumps({"datasets": sample}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {_rel(args.sample_out)}")

    if not args.no_figures:
        fig = plot_samples(datasets, args.figure, per_class=args.samples_per_class)
        print(f"-> {_rel(fig)}")

    print(f"\n完成：{time.time() - t0:.0f}s"
          + (f"，{len(warns)} 项警告" if warns else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
