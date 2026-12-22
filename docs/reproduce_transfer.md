# 复核 B14 至 B17

## 只用 Git 中的公开文件

在仓库根目录用 Python 标准库运行以下命令。之前的 B12、B13 可以用 [B9 至 B13 的说明](reproduce_weighted.md) 复核。

```bash
python3 -B experiments/verify_size_shift.py
python3 -B experiments/verify_shrinkage.py
python3 -B experiments/verify_stability.py
python3 -B experiments/verify_robust.py
```

B14 的 `paired.csv` 保留每个场景在重复训练中选过的动作、频数和实际损失，未包含每次抽样的动作顺序。`draws.csv` 保留抽样掩码的摘要、训练量与同源计数。B15 和 B17 的完整外折预测保存在 `oof.csv`。B16 和 B17 重训时，`changes.csv` 仅记录任一方法与作者模型不同的场景。未出现的行可以从原模型 A 还原。B16 与 B17 的 `slot` 表示对同一评价来源额外移除的第几个来源，按名称排序，从 0 开始。

公开脚本检查基线、选择结果、动作及已发表代价的一致性、训练规模、配对分解、汇总与稀疏表。B17 主实验也可以用已发表的 3,874 个候选复核选择规则。公开表不足以重新拟合或独立还原所有内层预测、重训候选与重抽区间。

## 从开发集归档完整复跑

使用 [B3 开发输入](reproduce_cv.md) 和 [B12 的固定版本矩阵](reproduce_weighted.md)。原始请求流、测试序列与 LightGBM 模型文件均不需要。程序只接受校验匹配的派生输入和矩阵。建议沿用 NumPy 2.4.6 和 SciPy 1.18.1。各脚本在新目录写结果，并用 Git 中对应前轮的记录校验锚点。`--jobs` 控制并行度，可根据可用核心和内存降低。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B scripts/prepare_inputs.py
input=development_inputs.npz
matrix=upstream/hf-s4fifo/cost_matrix.npy
out=results/recheck_transfer
python3 -B experiments/test_transfer_controls.py
python3 -B experiments/size_shift.py "$input" --matrix "$matrix" --out "$out/size_shift" --jobs 38
python3 -B experiments/size_interaction.py --out "$out/size_shift"
python3 -B experiments/check_size_shift.py "$input" --matrix "$matrix" --report "$out/size_shift" --jobs 12 > "$out/size_shift/check.json"
python3 -B experiments/shrinkage.py "$input" --matrix "$matrix" --out "$out/shrinkage" --jobs 12
python3 -B experiments/check_shrinkage.py "$input" --matrix "$matrix" --report "$out/shrinkage" --jobs 10 > "$out/shrinkage/check.json"
python3 -B experiments/source_stability.py "$input" --matrix "$matrix" --out "$out/source_stability" --jobs 14
python3 -B experiments/robust_mix.py "$input" --matrix "$matrix" --out "$out/robust_mix" --jobs 14
python3 -B experiments/robust_stress.py "$input" --matrix "$matrix" --out "$out/robust_mix/stress" --jobs 14
python3 -B experiments/check_robust.py "$input" --matrix "$matrix" --report "$out/robust_mix" --jobs 16 > "$out/robust_mix/check.json"
```

## 独立数值检查

- [B14](../reports/size_shift/check.json) 重构 3,800 个训练掩码及温度。用稠密正规方程抽查全部 38 个来源与折组合的第一次训练，并核对 Tencent CBS 每折的全部 100 次，合计 533 套训练输入、1,080,756 个动作。
- [B15](../reports/shrinkage/check.json) 重构 55 套拟合，枚举 7,634 个交点及区间候选。检查 39,420 个外层动作及代价。
- [B16、B17](../reports/robust_mix/check.json) 对 175 个训练集分别做一次双右端的 Cholesky 求解，共 350 个端点。独立复核 939,510 个动作和 165 个内层目标最优值。数值检查用 Git 中的 B16 记录及指定 B17 目录。
- 所有主要区间按固定预测重抽整条序列 10,000 次，种子 282。重复训练时，先在每个场景内平均各次实际损失，保持同一序列的两档容量配对。B14 的 `mc_se` 是重复训练抽样均值的模拟标准误，不代表来源迁移的统计不确定性。
- 用 `python3 -B experiments/plot_transfer.py` 根据 Git 中的公开汇总重画图，需要 Matplotlib 与 Noto Sans CJK 字体。
