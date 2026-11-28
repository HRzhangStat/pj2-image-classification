#!/usr/bin/env python3
"""B：全局颜色特征。

输入  data/manifest.json
输出  outputs/features/global_{dataset}_{method}.npz

支持的 method（至少实现前两个）：
    rgb_hist           RGB 三通道直方图拼接
    hsv_hist           HSV 三通道直方图拼接
    color_moments      每通道均值/标准差/偏度（9 维）
    hsv_hist_spatial   2×2 分块 + HSV 直方图

用法:
    python src/global_features.py --dataset food101 --method hsv_hist
    python src/global_features.py --dataset imagenette --method hsv_hist --bins 8
"""
from __future__ import annotations

import argparse
import json
import hashlib
import time

import cv2
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.json"
OUT = ROOT / "outputs" / "features"
METHODS = ("rgb_hist", "hsv_hist", "color_moments", "hsv_hist_spatial")


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["datasets"]


def extract_feature(image_path: Path, method: str, bins: int) -> np.ndarray:
    """BGR 解码；RGB/HSV 边缘直方图拼接并整体 L1 归一化。

    RGB 范围 [0,256)，HSV 范围 [0,180),[0,256),[0,256)。
    矩使用 RGB/255，按 R/G/B 的 mean,std,skew 排列；skew 为
    E[(x-mean)^3]/std^3，常量通道为 0。空间块按左上、右上、左下、右下
    排列，floor 中点切分，奇数余量归右/下，各块等权。无任何拟合变换。
    """
    if method not in METHODS:
        raise ValueError(f"未知方法: {method}")
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
        raise ValueError("bins 必须为正整数")
    image_path = Path(image_path)
    try:
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error) as exc:
        raise ValueError(f"读图失败: {image_path}") from exc
    if image is None:
        raise ValueError(f"读图失败: {image_path}")
    if method == "color_moments":
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
        pixels = rgb.reshape(-1, 3)
        mean = pixels.mean(axis=0)
        centered = pixels - mean
        std = np.sqrt(np.mean(centered ** 2, axis=0))
        skew = np.zeros(3)
        np.divide(np.mean(centered * centered * centered, axis=0), std ** 3,
                  out=skew, where=std > 1e-12)
        vec = np.stack([mean, std, skew], axis=1).ravel()
    else:
        is_rgb = method == "rgb_hist"
        converted = cv2.cvtColor(image, cv2.COLOR_BGR2RGB if is_rgb else cv2.COLOR_BGR2HSV)
        ranges = [256, 256, 256] if is_rgb else [180, 256, 256]

        def histogram(block):
            h = np.concatenate([cv2.calcHist([block], [c], None, [bins], [0, upper]).ravel()
                                for c, upper in enumerate(ranges)]).astype(np.float64)
            return h / h.sum()

        if method == "hsv_hist_spatial":
            h, w = converted.shape[:2]
            if min(h, w) < 2:
                raise ValueError(f"2×2 分块要求宽高至少 2: {image_path} ({h}x{w})")
            blocks = [converted[y0:y1, x0:x1]
                      for y0, y1 in [(0, h // 2), (h // 2, h)]
                      for x0, x1 in [(0, w // 2), (w // 2, w)]]
            vec = np.concatenate([histogram(block) for block in blocks]) / 4.0
        else:
            vec = histogram(converted)
    vec = vec.astype(np.float32)
    if not np.isfinite(vec).all():
        raise ValueError(f"特征含非有限值: {image_path}")
    return vec


def build_split(items: list[dict], method: str, bins: int) -> np.ndarray:
    rows = []
    for i, it in enumerate(items):
        vec = extract_feature(ROOT / it["path"], method, bins)
        rows.append(vec.astype(np.float32))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(items)}")
    if not rows:
        raise ValueError("划分不能为空")
    return np.stack(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["food101", "imagenette"])
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None, help="仅用于真实图片冒烟；必须指定 --out")
    args = ap.parse_args()
    if args.bins < 1:
        ap.error("bins 必须为正整数")
    if args.limit is not None and (args.limit < 1 or args.out is None):
        ap.error("--limit 必须为正整数且必须指定独立 --out")
    out = args.out or (OUT / ("bins" + str(args.bins)) / f"global_{args.dataset}_{args.method}.npz"
                       if args.bins != 8 and args.method != "color_moments"
                       else OUT / f"global_{args.dataset}_{args.method}.npz")
    if out.exists():
        ap.error(f"输出已存在，拒绝覆盖: {out}")

    data = load_manifest(args.manifest)[args.dataset]
    if args.limit is not None:
        data = dict(data, train=data["train"][:args.limit], test=data["test"][:args.limit])
    classes = data["classes"]
    if len(set(classes)) != len(classes):
        raise ValueError("classes 重复")
    start = time.perf_counter()
    name_to_idx = {c: i for i, c in enumerate(classes)}

    print(f"[{args.dataset}/{args.method}] 提取训练集")
    X_train = build_split(data["train"], args.method, args.bins)
    print(f"[{args.dataset}/{args.method}] 提取测试集")
    X_test = build_split(data["test"], args.method, args.bins)

    y_train = np.array([name_to_idx[it["label"]] for it in data["train"]], dtype=np.int32)
    y_test = np.array([name_to_idx[it["label"]] for it in data["test"]], dtype=np.int32)

    elapsed = time.perf_counter() - start
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        classes=np.array(classes),
        meta=json.dumps({"dataset": args.dataset, "method": args.method,
                         "dim": int(X_train.shape[1]), "params": {"bins": args.bins, "normalization": "none" if args.method == "color_moments" else "L1",
                         "channel_order": "RGB" if args.method in ("rgb_hist", "color_moments") else "HSV",
                         "ranges": [[0,256]]*3 if args.method == "rgb_hist" else ([[0,180],[0,256],[0,256]] if args.method != "color_moments" else [[0,1]]*3),
                         "moment_order": "channel-major mean,std,standardized_skew; population moments; constant skew=0",
                         "spatial": "row-major 2x2; floor midpoints; equal block weight" if args.method == "hsv_hist_spatial" else None,
                         "resize": None}, "extraction_seconds": elapsed,
                         "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                         "limit": args.limit}),
    )
    print(f"-> {out}  dim={X_train.shape[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())