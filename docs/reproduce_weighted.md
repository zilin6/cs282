# 复核局部加权回归与来源迁移

## 公开结果复核

在仓库根目录运行 `python3 -B experiments/verify_weighted.py`。脚本仅用标准库，从 B9 至 B13 的 11 份折外预测核对 109 组总体比较、跨实验相同方法的动作与代价、各折拟合计数、训练强度、来源等权和去掉 Tencent CBS 评估行的汇总。它不重新训练，也无法从公开汇总独立还原未提供的向量误差。

## 从开发集归档完整复跑

使用仓库根目录的 [development_inputs.npz](../development_inputs.npz)，其用途和校验方式见 [B3 说明](reproduce_cv.md)。B12、B13 以及矩阵复核还需要[作者固定版本的 cost_matrix.npy](https://huggingface.co/spaces/hxia7/s4fifo-api/blob/2767c416e2aa6816bc43d28fdb65aa768bbb1110/cost_matrix.npy)。[准备脚本](../scripts/prepare_inputs.py)下载矩阵并核对 [SHA-256](../references/model.sha256)。若无法访问 Hugging Face，可从能联网的机器[下载原始文件](https://huggingface.co/spaces/hxia7/s4fifo-api/resolve/2767c416e2aa6816bc43d28fdb65aa768bbb1110/cost_matrix.npy)，复制到 `upstream/hf-s4fifo/cost_matrix.npy`，再运行同一脚本进行离线校验。它不会覆盖已有文件。不需要重新训练或运行 LightGBM。复跑环境为 Python 3.14、NumPy 2.4.6、SciPy 1.18.1。命令在仓库根目录运行，输出到新的空目录。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B scripts/prepare_inputs.py
input=development_inputs.npz
matrix=upstream/hf-s4fifo/cost_matrix.npy
out=results/recheck_weighted
python3 -B experiments/test_local_ridge.py
python3 -B experiments/test_source_transfer.py
python3 -B experiments/test_matrix_control.py
python3 -B experiments/test_locality.py
python3 -B experiments/local_ridge.py "$input" --out "$out/local_ridge" --jobs 5
python3 -B experiments/check_local_ridge.py "$input" --report "$out/local_ridge" > "$out/local_ridge/check.json"
python3 -B experiments/ridge_supervision.py "$input" --out "$out/ridge_supervision" --jobs 5
python3 -B experiments/source_transfer.py "$input" --out "$out/source_transfer" --jobs 10
python3 -B experiments/matrix_control.py "$input" --matrix "$matrix" --out "$out/matrix_control" --jobs 15
python3 -B experiments/check_matrix_control.py "$input" --matrix "$matrix" --report "$out/matrix_control" > "$out/matrix_control/check.json"
python3 -B experiments/locality.py "$input" --matrix "$matrix" --out "$out/locality" --jobs 15
```

上述脚本保留 Git 中各轮的对照结果作为核对基准。B10 的共享强度表读取 B9 已提交的共享步长，B9 独立复算这些步长。B9、B10 和 B12 也逐行校验上一轮的指定方法。按来源留出的表里 `source` 是留出来源，`fold` 仅保留原来的五折行标识。

## 数值与统计检查

- [B9](../reports/local_ridge/README.md) 用共轭梯度求解，另用独立的稠密正规方程、Cholesky 分解和全交点枚举核对。见 [check.json](../reports/local_ridge/check.json)。
- [B10](../reports/ridge_supervision/README.md) 和 [B11](../reports/source_transfer/README.md) 使用相同求解器。B12 独立复核脚本同时核对它们的指定固定步长决策。
- [B12](../reports/matrix_control/README.md) 的独立复核用两套划分的 15 个训练集重新构造方程。见 [check.json](../reports/matrix_control/check.json)。[B13](../reports/locality/README.md) 的共享权重模型通过两个对称矩阵的特征分解求解，逐折验证迹、矩阵总和和正规方程残差。
- 所有收益按前一种方法的 Regret 减去后一种计算。区间按固定外折预测重抽 10,000 次，种子 282，以同一序列的两种容量为一个单位。没有重复拟合、来源重抽或多重比较校正。
- `python3 -B experiments/plot_weighted.py` 从公开汇总表重新生成图，需要 Matplotlib 与 Noto Sans CJK 字体。不同的线性代数库和机器可能带来浮点末位差异。
