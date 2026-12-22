# 如何复核开发集五折实验

所有命令均从仓库根目录运行。可公开复核折分、已选动作和配对结果。重新拟合使用随仓库提供的开发集归档。

## 1　只使用已提交的文件

```bash
python3 -B experiments/verify_cv.py
```

该脚本仅使用 Python 标准库。它校验[输出清单](../reports/cv/manifest.json)里的文件哈希、来源和每折数量、两档容量是否同折、相同动作的代价是否一致，并从[逐场景记录](../reports/cv/oof.csv)重算总体点估计、最优次数、胜平负与改选重合数。无需下载原始流量或运行作者模型。

表中的 `trace_id` 是用种子、来源及公开序列名生成的固定代号。相同代号的两行分别表示 0.1% 和 10% 容量。`A_action` 和 `A_pp` 是原动作与对应的 Regret，B、C、D、U、V 的字段命名相同。方法定义见[实验方案](residual_cv.md)。

## 2　用仓库中的开发集重新拟合

需要 Python 3.10 以上及 NumPy。研究环境使用 Python 3.14 和 NumPy 2.4.6。[development_inputs.npz](../development_inputs.npz) 已放在仓库根目录，SHA-256 见[清单](../reports/cv/manifest.json)的 `input_sha256`。文件由 [prepare_cv.py](../cost_information/full/prepare_cv.py) 生成，仅包含开发集。每条序列两行，顺序为 0.1% 和 10% 容量。同一序列两行始终同折。

| 字段 | 形状 | 用途 |
|---|---|---|
| `trace_id`、`source`、`ratio` | 各 6,570 | 序列代号、来源、容量比例 |
| `x` | 6,570 × 73 | 前 20% 请求的特征 |
| `risk` | 6,570 × 18 | 冻结的作者模型对每个候选给出的风险，取最小值得到基线选择 |
| `c` | 6,570 × 18 | 每个候选相对最优多出的未命中次数，按 FIFO 归一化 |
| `d` | 6,570 × 18 | 从 `c` 减去作者矩阵对应最优编号的列，再减去行均值 |
| `pp` | 6,570 × 18 | 相对最优多出的未命中率，单位为百分点 |

训练只在训练折读取真实代价。预测时使用前缀特征和冻结评分，选定配置后再用留出数据的 `pp` 评分。归档没有原始请求、作者权重和早期测试集。

```bash
python3 -B experiments/test_cv.py
python3 -B experiments/residual_cv.py development_inputs.npz --out results/recheck
python3 -B experiments/diagnose_cv.py development_inputs.npz --report results/recheck
```

主脚本用岭回归的正规方程拟合。诊断脚本用增广最小二乘、独立计算的类均值和截距重新预测，并在比较全部动作与代价后计算两种均方误差。核对新目录的 `summary.csv`、`contrasts.csv` 和 `loss_diagnostics.csv` 与[本轮报告](../reports/cv/README.md)。不同线性代数库可能在最后几位有浮点差异。再次运行请用新输出目录。

## 3　可选，从历史回放重新生成派生输入

如果研究环境里已有首轮 `development.csv` 和[四个作者推理文件](historical_runs.md)，可以从头计算冻结的发布模型风险。输入文件固定匹配 B2 记录的摘要，脚本不会重训作者模型。仅在全新的工作目录中执行下面这组命令，已有缓存时直接使用第 2 节的派生输入。

```bash
(
  set -eu
  base=results/cost_information/full
  test ! -e "$base/residual_cv"
  test ! -e "$base/published_residual"
  mkdir -p "$base/published_residual"
  cp reports/published/lock.json "$base/published_residual/lock.json"
  python3 -B cost_information/full/freeze_dev_public.py
  python3 -B cost_information/full/prepare_cv.py
)
```

生成的文件位于 `results/cost_information/full/residual_cv/development_inputs.npz`。冻结模型需要[历史推理依赖](../scripts/model-requirements.txt)。每条样本的原始残差只依赖该行回放和发布矩阵。所有来源分折、标准化及训练折类别均值分别在五折主脚本中处理。图表由 `experiments/plot_cv.py` 从已提交的配对比较表生成，依赖 Matplotlib 及 Noto Sans CJK 字体。
