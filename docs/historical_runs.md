# 首轮与 B2 实验复核指南

可以直接查看[首轮三条路线](../reports/initial/README.md)和[B2 作者模型加残差](../reports/published/README.md)。两轮共用 823 条留出序列。首轮残差修正加在自建线性分类器上，B2 加在作者发布的 LightGBM 和矩阵上。B2 是看过首轮结果后的补充实验。[后续五折分析](residual_cv.md)只用 3,285 条开发序列。

## 克隆后能做什么

仓库保留[学习与评分代码](../cost_information/full/)、回放核心源码、[来源计数](source_counts.csv)、实验协议、结果图、汇总表和部分审计记录。B2 另有[验证选参](../reports/published/tuning.csv)和 [120 次改选](../reports/published/switches.csv)。对照表中收益等于原模型 Regret 减修正后 Regret，正数代表改善。

以下命令在仓库根目录、已激活的独立 Python 环境中运行。历史环境使用 Python 3.14。合成测试只需 NumPy 和 SciPy，无需下载请求序列或作者权重，可检查残差恒等式、拟合顺序、冻结校验及模拟评分。

```bash
python -m pip install numpy==2.4.6 scipy==1.18.1
mkdir -p results/cost_information/full/scratch
python -B cost_information/full/test_residual.py
python -B cost_information/full/test_sequence.py
```

## 使用历史回放数据重跑首轮和 B2

[开发集归档](../development_inputs.npz)覆盖后续开发集实验，不含这两轮评估用的 823 条早期测试序列。以下操作仅在独立的新克隆中进行。Git 未收录历史实验的全量特征与标签、运行目录、作者权重、原始请求流和上游模拟器。仓库里的汇总表不能代替训练输入。组员已有派生数据时可以跳过原始回放。

1. 用 `python -m pip install -r scripts/model-requirements.txt` 安装推理依赖。从[固定版本的作者模型](https://huggingface.co/spaces/hxia7/s4fifo-api/tree/2767c416e2aa6816bc43d28fdb65aa768bbb1110)取得 `models/ensemble_models.joblib`、`cost_matrix.npy`、`model_metadata.json`、`predictor.py`，保留相对路径放在 `upstream/hf-s4fifo/` 下。加载前执行 `head -n 4 references/model.sha256 | sha256sum -c -` 校验。第五项仅供 C 端使用。
2. 在 `results/cost_information/full/` 下备好同批次的 `assembled.json`、`development.csv`、`dataset.csv`、`final_counts.csv`、`final_split.csv` 和 `trace_audit.csv`。首轮的 `sequence.py` 会逐个核对清单中文件的哈希。
3. 若已备好首轮运行目录，可直接跳到 B2。B2 拟合需要 `sequence/01_residual/lock.json`，评分另需 `sequence/holdout/` 下的 `score_manifest.json`、`choices.csv` 和 `scores.npz`。若没有首轮运行目录，可在空输出路径按原顺序生成。

```bash
(
  set -eu
  test ! -e results/cost_information/full/sequence
  for stage in 01_residual 02_softmax 03_regression score; do
    python -B cost_information/full/sequence.py "$stage"
  done
)
```

B2 旧程序按固定路径读取协议。首次在新克隆中运行时，将[可移植协议](published_residual.md)复制到该路径。副本去掉了原环境的路径和运行说明，因此新生成的协议哈希与[历史锁定记录](../reports/published/lock.json)不同。保留两者，按报告中的数值核对结果。下列命令遇到已存在的协议或输出目录会停止。

```bash
(
  set -eu
  protocol=cost_information/full/PUBLISHED_RESIDUAL.md
  out=results/cost_information/full/b2_reproduction
  test ! -e "$protocol"
  test ! -e "$out"
  cp -n docs/published_residual.md "$protocol"
  for stage in fit score; do
    python -B cost_information/full/published_residual.py "$stage" --out "$out"
  done
)
```

核对新输出的 `summary.csv` 和[历史汇总](../reports/published/summary.csv)。总体 Regret 约为 0.18846 → 0.19828 个百分点。只有另备了 `status/<序列名>.json` 的逐序列原始回放计数，才能继续执行 `python -B cost_information/full/published_residual.py audit --out results/cost_information/full/b2_reproduction`，逐项核对两套决策。
