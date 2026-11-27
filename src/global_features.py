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
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.json"
OUT = ROOT / "outputs" / "features"
METHODS = ("rgb_hist", "hsv_hist", "color_moments", "hsv_hist_spatial")


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["datasets"]


def extract_feature(image_path: Path, method: str, bins: int) -> np.ndarray:
    """对单张图提取颜色特征，返回 float32 向量。

    TODO(B):
      - 用 cv2.imread 读图（注意路径含中文时用 imdecode）
      - rgb_hist: 每通道 bins 个 bin，拼接后 L1 归一化，维度 3*bins
      - hsv_hist: 先 cv2.cvtColor 到 HSV，H 通道可取 180 个 bin 再合并
      - color_moments: 每通道 3 阶矩，共 9 维
      - hsv_hist_spatial: 2×2 分块，每块 HSV 直方图，维度 4*3*bins
    """
    raise NotImplementedError("B 实现：颜色特征提取")


def build_split(items: list[dict], method: str, bins: int) -> np.ndarray:
    rows = []
    for i, it in enumerate(items):
        vec = extract_feature(ROOT / it["path"], method, bins)
        rows.append(vec.astype(np.float32))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(items)}")
    return np.stack(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["food101", "imagenette"])
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    data = load_manifest(args.manifest)[args.dataset]
    classes = data["classes"]
    name_to_idx = {c: i for i, c in enumerate(classes)}

    print(f"[{args.dataset}/{args.method}] 提取训练集")
    X_train = build_split(data["train"], args.method, args.bins)
    print(f"[{args.dataset}/{args.method}] 提取测试集")
    X_test = build_split(data["test"], args.method, args.bins)

    y_train = np.array([name_to_idx[it["label"]] for it in data["train"]], dtype=np.int32)
    y_test = np.array([name_to_idx[it["label"]] for it in data["test"]], dtype=np.int32)

    out = args.out or (OUT / f"global_{args.dataset}_{args.method}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        classes=np.array(classes),
        meta=json.dumps({"dataset": args.dataset, "method": args.method,
                         "dim": int(X_train.shape[1]), "params": {"bins": args.bins}}),
    )
    print(f"-> {out}  dim={X_train.shape[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())