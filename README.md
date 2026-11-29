# PJ2 图像分类：颜色特征 vs 局部特征

课程：智能信息处理的统计方法 · 组 14-1

用**全局颜色特征**和**局部特征**分别做基于内容的图像分类，并在 Food-101（6 类）和 Imagenette（10 类）上比较结果。

- 截止：**2026 年 12 月 2 日 23:59**
- 汇报：**2026 年 12 月 3 日**课上
- 提交：`Project2-学号-姓名-组号.docx`（一位同学提交即可）

---

## 目录结构

```
pj2-image-classification/
├── data/
│   ├── raw/                    # 数据集（不入库）
│   │   ├── food-101-coursework-6classes/
│   │   └── imagenette2-320/
│   └── manifest.json           # A 生成的数据清单
├── src/
│   ├── data_prep.py            # A：数据集 → manifest.json
│   ├── global_features.py      # B：颜色特征 → features_global_*.npz
│   ├── local_features.py       # C：SIFT/ORB + BoVW → features_local_*.npz
│   ├── classifiers.py          # D：特征 → 预测结果
│   ├── evaluate.py             # D：预测 → 精度、混淆矩阵
│   └── pipeline.py             # 组长：一键串起来
├── experiments/
│   ├── exp_global.py           # B：颜色特征方法对比
│   ├── exp_local.py            # C：词袋参数对比
│   └── exp_compare.py          # E：全局 vs 局部、两个数据集
├── outputs/                    # 实验特征、预测、指标与结果图表
├── report/                     # 报告，按章节分文件
├── scripts/                    # 环境、数据、自检、出报告
└── tests/test_contract.py      # 接口契约测试
```

---

## 数据

| 数据集 | 类别 | 训练 | 测试 | 图像尺寸 |
|---|---:|---:|---:|---|
| Food-101（6 类） | sushi, tacos, takoyaki, tiramisu, tuna_tartare, waffles | 750/类 | 250/类 | 原始尺寸不一 |
| Imagenette（10 类） | tench, English springer, cassette player, chain saw, church, French horn, garbage truck, gas pump, golf ball, parachute | 约 9.5k | 约 3.9k | 320px 短边 |

数据集放在 `data/raw/`，**不提交到仓库**。新同学执行：

```bash
bash scripts/prepare_data.sh
```

脚本会检查 `data/raw/` 是否存在，然后调用 `src/data_prep.py` 生成 `data/manifest.json`。

---

## 接口约定（重要）

**模块之间只通过文件通信，不互相 import。**

### 1. `data/manifest.json`（A 产出）

```json
{
  "datasets": {
    "food101": {
      "classes": ["sushi", "tacos", "..."],
      "train": [{"path": "data/raw/food-101-coursework-6classes/images/sushi/100332.jpg",
                 "label": "sushi"}],
      "test":  [{"path": "...", "label": "sushi"}]
    },
    "imagenette": { "classes": ["tench", "..."], "train": [...], "test": [...] }
  }
}
```

- `path` 一律是**相对仓库根目录**的路径
- `label` 是类别名字符串，不是下标

### 2. 特征文件（B / C 产出）

`outputs/features/{global|local}_{dataset}_{method}.npz`，包含：

| 键 | 形状 | 说明 |
|---|---|---|
| `X_train` | (n_train, D) float32 | 训练特征 |
| `y_train` | (n_train,) int32 | 训练标签（`classes` 的下标） |
| `X_test` | (n_test, D) float32 | 测试特征 |
| `y_test` | (n_test,) int32 | 测试标签 |
| `classes` | (C,) str | 类别名，顺序固定 |
| `meta` | 标量字符串 | JSON：`{"dataset","method","dim","params"}` |

**规则**：词袋/标准化等任何"从数据学到的参数"，只能在 **train** 上拟合，再套用到 test。

### 3. 预测文件（D 产出）

`outputs/pred/{dataset}_{method}_{clf}.json`：

```json
{
  "dataset": "food101", "method": "hsv_hist", "classifier": "svm",
  "accuracy": 0.512,
  "classes": ["sushi", "..."],
  "y_true": [0, 3, 1, "..."],
  "y_pred": [0, 2, 1, "..."],
  "confusion": [[125, 3, "..."]]
}
```

### 4. 评估结果（D 产出）

`outputs/metrics/{dataset}_{method}_{clf}.json`，在预测文件基础上增加：

```json
{"macro_f1": 0.49, "per_class": {"sushi": {"precision": 0.55, "recall": 0.51, "f1": 0.53}}}
```

---

## 快速开始

```bash
bash scripts/setup_env.sh          # 建 conda 环境 pj2
conda activate pj2

bash scripts/prepare_data.sh       # 生成 manifest

python src/global_features.py --dataset food101 --method hsv_hist
python src/classifiers.py --features outputs/features/global_food101_hsv_hist.npz --clf svm
python src/evaluate.py --pred outputs/pred/food101_hsv_hist_svm.json

python src/local_features.py --dataset food101 --method sift_bovw --vocab 256
python src/classifiers.py --features outputs/features/local_food101_sift_bovw.npz --clf svm
python src/evaluate.py --pred outputs/pred/food101_sift_bovw_svm.json

python src/pipeline.py --dataset food101    # 一键全流程
```

---

## 报告

`report/` 下按章节分文件，最后用 `bash scripts/build_report.sh` 合并成 docx：

| 文件 | 负责 |
|---|---|
| `00-封面与分工.md` | 组长 |
| `01-方法.md` | E |
| `02-实验结果.md` | D + E |
| `03-结论.md` | 组长 |

---

## 协作

见 [CONTRIBUTING.md](CONTRIBUTING.md)。**不要 fork**，直接 clone 主仓库，开分支、提 PR。
