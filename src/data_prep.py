#!/usr/bin/env python3
"""PJ2 数据准备：把两个数据集整理成统一的 manifest.json。

输入  data/raw/food-101-coursework-6classes/、data/raw/imagenette2-320/
输出  data/manifest.json（完整）
      data/manifest.sample.json（每类每划分 3 张，便于接口调试，可入库）

用法:
    python src/data_prep.py
    python src/data_prep.py --check-only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FOOD = RAW / "food-101-coursework-6classes"
IMAGENETTE = RAW / "imagenette2-320"

# ImageNet wnid → 可读类名（Imagenette 官方映射）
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


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def build_food() -> dict:
    images = FOOD / "images"
    meta = FOOD / "meta"
    if not images.is_dir():
        raise SystemExit(f"找不到 Food-101 图像目录: {images}")

    train_ids = json.loads((meta / "train.json").read_text(encoding="utf-8"))
    test_ids = json.loads((meta / "test.json").read_text(encoding="utf-8"))
    classes = sorted(train_ids)

    def items(mapping):
        out = []
        for label in classes:
            for stem in mapping[label]:
                path = images / f"{stem}.jpg"
                if not path.exists():
                    raise SystemExit(f"缺图片: {path}")
                out.append({"path": _rel(path), "label": label})
        return out

    return {"classes": classes, "train": items(train_ids), "test": items(test_ids)}


def build_imagenette() -> dict:
    if not IMAGENETTE.is_dir():
        raise SystemExit(f"找不到 Imagenette 目录: {IMAGENETTE}")

    classes = sorted(WNID_TO_NAME.values())
    name_to_idx = {n: i for i, n in enumerate(classes)}

    def items(split_dir: Path):
        out = []
        for wnid, name in sorted(WNID_TO_NAME.items()):
            d = split_dir / wnid
            if not d.is_dir():
                raise SystemExit(f"缺类别目录: {d}")
            for path in sorted(d.glob("*.JPEG")):
                out.append({"path": _rel(path), "label": name})
            if name_to_idx.get(name) is None:  # 理论不会发生
                raise SystemExit(f"类别不在列表: {name}")
        return out

    return {"classes": classes,
            "train": items(IMAGENETTE / "train"),
            "test": items(IMAGENETTE / "val")}


def summarize(datasets: dict) -> None:
    for name, d in datasets.items():
        classes = d["classes"]
        tr, te = d["train"], d["test"]
        tr_counts = {c: 0 for c in classes}
        te_counts = {c: 0 for c in classes}
        for it in tr:
            tr_counts[it["label"]] += 1
        for it in te:
            te_counts[it["label"]] += 1
        print(f"[{name}] {len(classes)} 类，训练 {len(tr)}，测试 {len(te)}")
        print(f"  训练每类: {min(tr_counts.values())} ~ {max(tr_counts.values())}")
        print(f"  测试每类: {min(te_counts.values())} ~ {max(te_counts.values())}")


def sample(datasets: dict, per_class: int = 3) -> dict:
    out = {}
    for name, d in datasets.items():
        entry = {"classes": d["classes"], "train": [], "test": []}
        for split in ("train", "test"):
            seen = {}
            for it in d[split]:
                if seen.get(it["label"], 0) < per_class:
                    entry[split].append(it)
                    seen[it["label"]] = seen.get(it["label"], 0) + 1
        out[name] = entry
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "manifest.json")
    ap.add_argument("--sample-out", type=Path,
                    default=ROOT / "data" / "manifest.sample.json")
    ap.add_argument("--check-only", action="store_true", help="只校验，不写文件")
    args = ap.parse_args()

    datasets = {"food101": build_food(), "imagenette": build_imagenette()}
    summarize(datasets)

    if args.check_only:
        print("校验通过（未写文件）")
        return 0

    manifest = {"datasets": datasets}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    args.sample_out.write_text(
        json.dumps({"datasets": sample(datasets)}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    print(f"-> {args.out} ({args.out.stat().st_size / 1048576:.1f} MB)")
    print(f"-> {args.sample_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())