# CS282 · S4-FIFO 的配置选择与样本级代价

**全局代价矩阵把同一最优类别下的错误代价取了平均。用前 20% 的请求预测被平均掉的差异，能帮助缓存选到更好的配置吗？**

我们用 [S4-FIFO 论文](https://www.usenix.org/system/files/osdi26-xia.pdf) 和[作者发布的选参模型](https://huggingface.co/spaces/hxia7/s4fifo-api)研究这个问题。课程主线是经验风险最小化、多分类 Logistic Regression、岭回归与正则化，以及预测误差和决策代价的关系。

## 最新结果 · 2026-12-19

[B4 · 修正强度](reports/strength/README.md) · [B5 · 决策导向学习](reports/direction/README.md) · [同单位监督对照](reports/supervision/README.md) · [复核方法](docs/reproduce_decisions.md)

在 3,285 条开发序列上，原模型损失最大的 315 个场景（Regret ≥ 1 个百分点）贡献了 64.18% 的总损失。上轮的类内残差只能改变其中 8 个场景的选择。即使事后知道真实代价，为每个场景单独挑选 0 到 1 之间最有利的修正强度，最多也只能减少原模型约 0.92% 的额外损失。

这次我们从 Softmax 导数出发，直接按配置选择代价学习修正方向。按 FIFO 归一化训练的方向，能改变 315 个高代价场景中的 46 个，内层选步长后实际改变 32 个。平均 Regret 从 0.18364 降至 0.18097 个百分点。**95% 配对区间仍包含零。** 保持代价单位和步长相同后，逐样本监督相对类别均值只改善 0.00030 个百分点，仍不足以确认样本级信息带来了稳定收益。

![高代价场景的改选次数与总体决策收益](reports/direction/coverage.png)

## 按研究顺序阅读

| 阶段 | 研究问题 | 主要发现 |
|---|---|---|
| [建模与计划](docs/research_plan.md) | 最优类别和全局代价矩阵保留了哪些信息？ | 即使分类概率准确，类内代价差异仍可能改变最优决策。 |
| [首轮三条学习路线](reports/initial/README.md) | 残差、代价敏感 Softmax 和完整代价回归能否改善选择？ | 三者均未超过作者发布模型。固定岭回归时，用逐样本代价代替类均值带来 3.62% 的相对改善。 |
| [B2 · 冻结作者模型](reports/published/README.md) | 在发布的 LightGBM 和矩阵上只加残差会怎样？ | 多选中 17 次最优配置，Regret 却从 0.18846 升至 0.19828 个百分点。 |
| [B3 · 分解残差](reports/cv/README.md) | 改选来自全局偏移，还是随样本变化的修正？ | 截距可以重现大部分改选。单独学习类内差异也未显示可靠的决策收益。 |
| [B4 · 决定修正强度](reports/strength/README.md) | 只改变原有残差的使用比例能否奏效？ | 按实际代价选强度，能减少相对完整残差的误改，仍未稳定超过原模型。 |
| [B5 · 学习新的修正方向](reports/direction/README.md) | 换成期望选参损失能否触及更多高代价决策？ | 在相同尺度约束下，FIFO 决策梯度可以改变 46 个高代价场景，平方误差方向只有 4 个。 |
| [补充 · 分离监督信息的作用](reports/supervision/README.md) | 两边用相同强度，逐样本代价还有用吗？ | 两种代价单位下均观察到微弱正向差异，区间均跨零。 |

**如何读数**　Regret 是相对同一场景下 18 个候选中最优者额外产生的未命中率，单位为百分点，越小越好。图里的收益等于对照 Regret 减去改法 Regret，正数表示改善。

## 数据与比较边界

论文目录中可匹配到公开二进制文件的 4,108 条序列全部参与回放，覆盖 [10 个来源](docs/source_counts.csv)。按来源在整条序列层面划分约 80% 开发、20% 测试。每条序列的两档容量始终同组。首轮和 B2 使用同一批 823 条测试序列，B3 在开发集内部做五折分析，B4 和 B5 在相同外折中再用四折学习强度。不同数据集的结果应分开理解。

作者的原始划分和发布权重的训练名单未能核实。本文把发布模型用作固定参照。原论文的对照结果、相同模型下监督信息的比较和本项目的开发集诊断各有不同的解释范围。

## 组员快速复核

```bash
git clone https://github.com/zilin6/cs282.git
cd cs282
python3 -B experiments/verify_cv.py
python3 -B experiments/verify_decisions.py
```

只需 Python 标准库，即可核对 6,570 个场景的折分、各组决策均值、配对统计和改选重合数。若要重新拟合，参见 [B4 与 B5 复跑说明](docs/reproduce_decisions.md)、 [B3 复跑说明](docs/reproduce_cv.md) 和[首轮、B2 复跑说明](docs/historical_runs.md)。仓库公开代码、实验方案、图表和逐场景决策摘要。原始请求、完整特征标签、作者权重与本地环境未上传。

[研究代码](cost_information/full/) · [五折实验与复核脚本](experiments/) · [按提交查看进度](https://github.com/zilin6/cs282/commits/main/)
