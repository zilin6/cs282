# B4、B5 和补充对照的复核方法

## 克隆后可直接运行

```bash
python3 -B experiments/verify_cv.py
python3 -B experiments/verify_decisions.py
```

只需 Python 标准库。第二条命令从四份折外记录复算 27 组总体比较的点估计、序列胜负、改选次数、获益与损失、原始高代价场景覆盖数，以及删除任一条序列后的均值范围。它还检查每个动作的代价与原模型记录是否一致。公开结果足以复核统计，无法从中还原全部候选的训练标签。

## 使用组内开发输入完整复跑

沿用 [B3 的派生输入与环境](reproduce_cv.md)。输入的 SHA-256 必须匹配 B3 清单，实验脚本只读这份开发文件。以下命令适用于仓库根目录，需要 NumPy。默认使用四个进程同时计算 B5 的方向。更换 CPU 或线性代数库时，记录最后几位可能有浮点差异。

```bash
set -e
export OPENBLAS_NUM_THREADS=1
input=development_inputs.npz
out=results/recheck_decisions
python3 -B experiments/test_decisions.py
python3 -B experiments/strength.py "$input" --out "$out/strength"
python3 -B experiments/coverage.py "$input" --out "$out/strength/coverage.csv"
python3 -B experiments/check_scale.py "$input" --out "$out/strength/scale.csv"
python3 -B experiments/check_strength.py "$input" --report "$out/strength"
python3 -B experiments/direction.py "$input" --out "$out/direction" --jobs 4
python3 -B experiments/check_direction.py "$input" --report "$out/direction"
python3 -B experiments/supervision.py "$input" --out "$out/supervision"
python3 -B experiments/check_supervision.py "$input" --report "$out/supervision"
```

每次使用新的输出目录。三个主脚本保留已有预测，遇到同名结果会停止。三个复核脚本各自写出 `search_check.json`。B4 检查器通过枚举所有线对的交点复核按最低风险直线筛选的求解器。B5 检查器用显式 Softmax 雅可比重新推导并计算方向。补充检查器还核对两边的共享强度及信息效应之差。图表由 `experiments/plot_direction.py` 根据 Git 中的汇总表生成，依赖 Matplotlib 与 Noto Sans CJK 字体。

## 结果目录

- [B4](../reports/strength/README.md) 只缩放 B3 的类内残差方向。M 以风险向量均方误差选强度，F 和 P 分别按实际 FIFO 归一化代价和百分点代价选强度。
- [B5](../reports/direction/README.md) 从原模型出发学习不同方向。Q、F、P、K 各自用同样的内层百分点代价规则选强度。比较只在同一阶段内使用字母简称。
- [补充对照](../reports/supervision/README.md) 的 C 和 F 共用一个强度，K 和 P 共用另一个强度。子目录 `unit` 将这四项的强度一律设为 1。
- 所有 `oof.csv` 的每一行都对应一个开发场景。每个方案的 `_action` 是所选的配置编号，`_pp` 为其相对 18 个候选最优值的额外未命中率，单位为百分点。区间仅针对选定的全部折外预测，不能替代独立重复训练和外部验证。
