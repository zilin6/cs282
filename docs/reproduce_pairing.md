# 复核 B18 至 B21

## 用公开记录核算

在 Git 仓库根目录运行以下命令，仅需 Python 标准库。

```bash
python3 -B experiments/verify_selective.py
python3 -B experiments/verify_alignment.py
python3 -B experiments/verify_recenter.py
python3 -B experiments/verify_projection.py
```

- [B18](../reports/selective/README.md) 复核 V、C、W 的选择、九次预测的相对代价、采用与拒绝、两个分组层次的随机采用期望。`pairs.csv` 的 `margin_0` 到 `margin_8` 按除当前评估来源外的九个来源名称排序。两个起点共 422 条分歧记录，部分对应同一场景。
- [B19](../reports/alignment/README.md) 的 `audit.csv` 给出两种划分下 W、B、第一次和最后一次打乱的动作、代价和两种回归误差。`*_frequency.csv` 按场景记录 200 次打乱后每个被选中过的配置、出现次数和代价。频数足以重算平均决策损失，不包含所有重复的顺序。
- [B20](../reports/recenter/README.md) 和 [B21](../reports/projection/README.md) 的 `oof.csv` 保留各固定方法、首尾两次打乱的动作、相应实际代价以及 200 次打乱的平均代价。`draws.csv` 按次报告收益，`mc.csv` 给出模拟均值标准误。两段程序交叉核对锚点、来源均值、实际改选与严重误改、置换均值及交互项。B20 的 D、E、F 只代表共用 V 缩放的 B、W、X。
- `source` 表示十次整来源留出，`fold` 表示来源内五折。收益是前一方法的 Regret 减后一方法的 Regret，单位为未命中率百分点。回归误差 `raw`、`scaled` 分别为校准前后的 FIFO 归一化加权平方误差。公开表不提供完整特征、全配置真实代价或全部打乱的逐行预测，不能单独用来重训或核实全部区间。

## 从开发集归档完整复跑

需要 [B3 的固定派生输入](reproduce_cv.md) 和 [B12 的原始矩阵](reproduce_weighted.md)，不读取原请求流、测试划分或作者的 LightGBM 权重文件。使用组内验证过的 NumPy 2.4.6 和 SciPy 1.18.1。每个并行任务一次求解多个右端，内存有限时建议减小 `--jobs`。下列命令在新目录写结果，脚本会对照 Git 中的前轮记录。目录已存在且非空时改用新的输出路径。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B scripts/prepare_inputs.py
input=development_inputs.npz
matrix=upstream/hf-s4fifo/cost_matrix.npy
out=results/recheck_pairing
python3 -B experiments/test_alignment.py
for entry in selective alignment recenter projection; do
  args=()
  if [ "$entry" != alignment ]; then args+=(--matrix "$matrix"); fi
  python3 -B "experiments/$entry.py" "$input" "${args[@]}" --out "$out/$entry" --jobs 15
  python3 -B "experiments/check_$entry.py" "$input" "${args[@]}" --report "$out/$entry" --jobs 15 > "$out/$entry/check.json"
done
```

四轮共生成 42 份 CSV 与 JSON 文件。所有数值重算只用开发输入。重画图可运行 `python3 -B experiments/plot_pairing.py`，读取 Git 内的公开结果，需要 Matplotlib 和 Noto Sans CJK 字体。

## 独立数值检查

| 阶段 | 方法 | 检查范围 |
|---|---|---|
| [B18](../reports/selective/check.json) | 稠密正规方程，独立重建额外删除后的评分 | 55 个训练集，3,798 个预测差值，52,560 个选择与代价 |
| [B19](../reports/alignment/check.json) | 共轭梯度，独立重建组均值与首尾打乱 | 60 次拟合，52,560 个选择与代价，105,120 个加权误差 |
| [B20](../reports/recenter/check.json) | 分别拟合四个目标及首尾打乱，检查修正可加性 | 90 次拟合，131,400 个选择与代价 |
| [B21](../reports/projection/check.json) | 二分求投影阈值，再用共轭梯度重拟合 | 60 次拟合，105,120 个选择与代价 |

B19 至 B21 主流程的每个训练折共享设计矩阵与正则项，稠密 Cholesky 分解一次求多组右端。独立数值检查关注固定模型与两端的打乱，未用第二种求解器逐个拟合中间 198 次。所有预测对照保留两档容量的配对关系，固定预测后以整条序列为单位重抽 10,000 次，种子 282。区间不含算法选择与跨来源重训的不确定性。
