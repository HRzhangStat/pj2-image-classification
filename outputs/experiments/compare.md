# 全局颜色与局部特征对比

主对照采用项目默认配置：HSV 直方图（8 bins）与 SIFT-BoVW（K=256），均使用 SVM。
基于两个数据集各自的官方测试集，配置在查看测试分数前固定。
差值为局部减全局，单位为百分点。

| 数据集 | HSV Acc./F1 | SIFT-BoVW Acc./F1 | Δ Acc. | Δ F1 |
|:--------------------|:--------------------------------|:--------------------------------|------------:|------------:|
| Food-101 | 35.87% / 35.87% | 55.07% / 55.08% | +19.20 | +19.21 |
| Imagenette | 42.01% / 42.02% | 56.64% / 56.47% | +14.63 | +14.45 |

来源为报告 2.3 中包 4 的 72 组正式结果。差值按已公布的两位小数计算。

## 已有官方测试结果

| 数据集 | 特征类型 | 配置 | 分类器 | Accuracy | Macro-F1 |
|---|---|---|---|---:|---:|
| Food-101 | 全局 | RGB (bins=8) | kNN | 25.87% | 25.02% |
| Food-101 | 全局 | RGB (bins=8) | SVM | 35.40% | 35.22% |
| Food-101 | 全局 | RGB (bins=8) | Logistic regression | 31.00% | 30.12% |
| Food-101 | 全局 | RGB (bins=16) | kNN | 23.93% | 22.82% |
| Food-101 | 全局 | RGB (bins=16) | SVM | 33.40% | 33.22% |
| Food-101 | 全局 | RGB (bins=16) | Logistic regression | 29.93% | 29.33% |
| Food-101 | 全局 | HSV (bins=8) | kNN | 27.67% | 27.23% |
| Food-101 | 全局 | HSV (bins=8) | SVM | 35.87% | 35.87% |
| Food-101 | 全局 | HSV (bins=8) | Logistic regression | 31.93% | 31.19% |
| Food-101 | 全局 | HSV (bins=16) | kNN | 27.07% | 26.16% |
| Food-101 | 全局 | HSV (bins=16) | SVM | 36.67% | 36.66% |
| Food-101 | 全局 | HSV (bins=16) | Logistic regression | 32.47% | 32.16% |
| Food-101 | 全局 | Color moments | kNN | 25.20% | 24.87% |
| Food-101 | 全局 | Color moments | SVM | 35.00% | 34.57% |
| Food-101 | 全局 | Color moments | Logistic regression | 33.73% | 32.17% |
| Food-101 | 全局 | Spatial HSV (bins=8) | kNN | 26.87% | 24.94% |
| Food-101 | 全局 | Spatial HSV (bins=8) | SVM | 37.07% | 37.07% |
| Food-101 | 全局 | Spatial HSV (bins=8) | Logistic regression | 34.00% | 33.36% |
| Food-101 | 局部 | SIFT-BoVW (K=64) | kNN | 33.80% | 33.74% |
| Food-101 | 局部 | SIFT-BoVW (K=64) | SVM | 46.60% | 46.62% |
| Food-101 | 局部 | SIFT-BoVW (K=64) | Logistic regression | 46.60% | 46.53% |
| Food-101 | 局部 | SIFT-BoVW (K=128) | kNN | 36.00% | 35.99% |
| Food-101 | 局部 | SIFT-BoVW (K=128) | SVM | 48.60% | 48.59% |
| Food-101 | 局部 | SIFT-BoVW (K=128) | Logistic regression | 47.47% | 47.23% |
| Food-101 | 局部 | SIFT-BoVW (K=256) | kNN | 34.27% | 34.14% |
| Food-101 | 局部 | SIFT-BoVW (K=256) | SVM | 55.07% | 55.08% |
| Food-101 | 局部 | SIFT-BoVW (K=256) | Logistic regression | 50.60% | 50.57% |
| Food-101 | 局部 | ORB-BoVW (K=64) | kNN | 24.60% | 24.32% |
| Food-101 | 局部 | ORB-BoVW (K=64) | SVM | 31.47% | 31.44% |
| Food-101 | 局部 | ORB-BoVW (K=64) | Logistic regression | 36.00% | 36.00% |
| Food-101 | 局部 | ORB-BoVW (K=128) | kNN | 25.00% | 23.92% |
| Food-101 | 局部 | ORB-BoVW (K=128) | SVM | 35.33% | 35.33% |
| Food-101 | 局部 | ORB-BoVW (K=128) | Logistic regression | 35.47% | 35.53% |
| Food-101 | 局部 | ORB-BoVW (K=256) | kNN | 26.20% | 25.60% |
| Food-101 | 局部 | ORB-BoVW (K=256) | SVM | 38.53% | 38.62% |
| Food-101 | 局部 | ORB-BoVW (K=256) | Logistic regression | 36.07% | 36.06% |
| Imagenette | 全局 | RGB (bins=8) | kNN | 30.01% | 30.69% |
| Imagenette | 全局 | RGB (bins=8) | SVM | 39.92% | 39.95% |
| Imagenette | 全局 | RGB (bins=8) | Logistic regression | 31.46% | 30.17% |
| Imagenette | 全局 | RGB (bins=16) | kNN | 30.06% | 30.52% |
| Imagenette | 全局 | RGB (bins=16) | SVM | 39.59% | 39.62% |
| Imagenette | 全局 | RGB (bins=16) | Logistic regression | 31.69% | 30.38% |
| Imagenette | 全局 | HSV (bins=8) | kNN | 34.11% | 34.75% |
| Imagenette | 全局 | HSV (bins=8) | SVM | 42.01% | 42.02% |
| Imagenette | 全局 | HSV (bins=8) | Logistic regression | 33.73% | 32.11% |
| Imagenette | 全局 | HSV (bins=16) | kNN | 33.02% | 33.75% |
| Imagenette | 全局 | HSV (bins=16) | SVM | 43.26% | 43.20% |
| Imagenette | 全局 | HSV (bins=16) | Logistic regression | 34.90% | 33.80% |
| Imagenette | 全局 | Color moments | kNN | 30.65% | 31.27% |
| Imagenette | 全局 | Color moments | SVM | 39.72% | 39.51% |
| Imagenette | 全局 | Color moments | Logistic regression | 31.08% | 30.00% |
| Imagenette | 全局 | Spatial HSV (bins=8) | kNN | 37.43% | 37.78% |
| Imagenette | 全局 | Spatial HSV (bins=8) | SVM | 47.26% | 47.15% |
| Imagenette | 全局 | Spatial HSV (bins=8) | Logistic regression | 38.85% | 37.63% |
| Imagenette | 局部 | SIFT-BoVW (K=64) | kNN | 35.13% | 35.24% |
| Imagenette | 局部 | SIFT-BoVW (K=64) | SVM | 50.78% | 50.54% |
| Imagenette | 局部 | SIFT-BoVW (K=64) | Logistic regression | 48.03% | 47.59% |
| Imagenette | 局部 | SIFT-BoVW (K=128) | kNN | 36.71% | 36.57% |
| Imagenette | 局部 | SIFT-BoVW (K=128) | SVM | 54.34% | 54.20% |
| Imagenette | 局部 | SIFT-BoVW (K=128) | Logistic regression | 51.59% | 51.15% |
| Imagenette | 局部 | SIFT-BoVW (K=256) | kNN | 35.64% | 35.12% |
| Imagenette | 局部 | SIFT-BoVW (K=256) | SVM | 56.64% | 56.47% |
| Imagenette | 局部 | SIFT-BoVW (K=256) | Logistic regression | 52.48% | 52.23% |
| Imagenette | 局部 | ORB-BoVW (K=64) | kNN | 23.01% | 22.67% |
| Imagenette | 局部 | ORB-BoVW (K=64) | SVM | 32.69% | 32.39% |
| Imagenette | 局部 | ORB-BoVW (K=64) | Logistic regression | 31.18% | 30.35% |
| Imagenette | 局部 | ORB-BoVW (K=128) | kNN | 23.39% | 23.58% |
| Imagenette | 局部 | ORB-BoVW (K=128) | SVM | 36.05% | 35.68% |
| Imagenette | 局部 | ORB-BoVW (K=128) | Logistic regression | 34.75% | 34.14% |
| Imagenette | 局部 | ORB-BoVW (K=256) | kNN | 23.77% | 23.74% |
| Imagenette | 局部 | ORB-BoVW (K=256) | SVM | 39.44% | 39.07% |
| Imagenette | 局部 | ORB-BoVW (K=256) | Logistic regression | 36.20% | 35.75% |

![两个数据集的官方测试准确率对比](compare.png)
