# B6 至 B8 的复核方法

## 只用公开文件

在仓库根目录运行以下命令，依赖 Python 3.10 或更新版本的标准库。

```bash
python3 -B experiments/verify_cv.py
python3 -B experiments/verify_decisions.py
python3 -B experiments/verify_followups.py
```

最后一条复核四份逐场景记录、34 组总体对比，以及 B6 的交叉分解、B7 的一致性条件和等量随机期望、B8 的方差与局部误差汇总。它还计算等量随机保留全部严重误改的概率。公开复核主要检查点估计和表间一致性，无法从已选动作还原全部候选标签。

## 从开发集归档完整复跑

沿用 [B3 的输入清单与环境](reproduce_cv.md)，需 NumPy。在仓库根目录将 `input` 指向同一份开发数据。每次选新的输出目录。主程序先核对文件的 SHA-256，再使用固定的 3,285 条开发序列。B6 重新求解 P、F 的内层步长并核对 B5。B7 沿用 B5 的 F 步长，B8 读取 B5 同单位比较的两组共享步长。若要从头重算这些步长，参见[上轮命令](reproduce_decisions.md)。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
input=development_inputs.npz
out=results/recheck_followups
python3 -B experiments/test_weighting.py
python3 -B experiments/test_consensus.py
python3 -B experiments/test_capacity.py
python3 -B experiments/weighting.py "$input" --out "$out/weighting" --jobs 5
python3 -B experiments/consensus.py "$input" --out "$out/consensus"
python3 -B experiments/capacity.py "$input" --out "$out/capacity"
python3 -B experiments/local_error.py "$input" --out "$out/capacity"
python3 -B experiments/check_capacity.py "$input" --report "$out/capacity" > "$out/capacity/check.json"
```

最后一行使用独立的分组均值和显式 Softmax 雅可比，检查两个步长设定下的 91,980 个动作和选中代价，以及 50 项平方和。`local_error.py` 只追加解释性统计，要求先生成 `variation.csv`。图由 `python3 -B experiments/plot_capacity.py` 从已提交的 `reports/capacity/actions.csv` 生成，依赖 Matplotlib 和 Noto Sans CJK。

## 阅读边界

- [B6](../reports/weighting/README.md) 中的 P、F 与 [B5 独立选步长](../reports/direction/README.md) 完全一致。[B7](../reports/consensus/README.md) 的 F 同样沿用这一组决策。
- [B8](../reports/capacity/README.md) 中的 C、F、K、P 与 [B5 共享步长](../reports/supervision/README.md) 完全一致。同一字母跨阶段的步长可能不同。
- 正收益表示前一种方法的 Regret 减后者的 Regret。全部总体区间采用固定预测上的 10,000 次整序列配对重抽，种子 282。每条序列两档容量始终一起重抽。没有在每次抽样中重新训练，也没有校正多重探索。
- 原作者训练名单未确认，以上结果限于当前开发数据与冻结参照。首轮和 B2 已经使用过本项目的测试划分，B3 之后的开发研究不再次读入测试序列。
