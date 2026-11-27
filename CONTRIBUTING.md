# 协作规范

## 分支与文件归属

| 成员 | 分支 | 负责文件 |
|---|---|---|
| 组长 张海容 | `feature/zhanghairong-pipeline` | `src/pipeline.py` `tests/` `scripts/` `report/00` `report/03` `README.md` `CONTRIBUTING.md` |
| 刘翔（A） | `feature/liuxiang-data` | `src/data_prep.py` `scripts/prepare_data.sh` |
| 谢云洁（B） | `feature/xieyunjie-global` | `src/global_features.py` `experiments/exp_global.py` |
| 徐璐歆（C） | `feature/xuluxin-local` | `src/local_features.py` `experiments/exp_local.py` |
| 马嘉晨（D） | `feature/majiachen-classifier` | `src/classifiers.py` `src/evaluate.py` `report/02-实验结果.md` |
| 黄昊（E） | `feature/huanghao-report` | `experiments/exp_compare.py` `report/01-方法.md` |

**一个文件只有一个主人。** 要改别人的文件，先在群里说。

---

## 日常流程

```bash
# 第一次
git clone https://github.com/HRzhangStat/pj2-image-classification.git
cd pj2-image-classification
git checkout -b feature/你的名字-任务
bash scripts/setup_env.sh
bash scripts/prepare_data.sh

# 每天开始前同步
git checkout main && git pull origin main
git checkout feature/你的名字-任务 && git merge main

# 提交
git add <你自己的文件>
git commit -m "feat(global): 加入 HSV 直方图"
git push origin feature/你的名字-任务
# 在 GitHub 上提 PR，组长合并
```

**不要 fork。** 所有人都直接 clone 主仓库、在分支上工作。

---

## 提交信息

```
feat(global): 加入 HSV 三维直方图
fix(local): 词袋只在训练集上拟合
docs(report): 补充 SIFT 原理
exp(compare): 增加两个数据集的对比表
```

前缀：`feat` / `fix` / `docs` / `exp` / `chore`

---

## 数据与产物

- `data/raw/`、`data/manifest.json`、`outputs/` **都不入库**（已在 `.gitignore`）
- 需要数据的人自己跑 `bash scripts/prepare_data.sh`
- 中间产物（`.npz`、`.pkl`）只放本地，需要共享时在群里发

---

## 提交前检查

```bash
bash scripts/check.sh
```

会检查：语法、每个脚本的 `--help`、接口契约。

---

## 合并规则

- PR 标题写清楚做了什么，例如 `[B] HSV 直方图完成，food101 提取 1.2 分钟`
- 描述里贴一张结果图或一行精度
- 组长 review 后合并，其他人不要自己合
