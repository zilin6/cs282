# CS282 · S4-FIFO 的配置选择与样本级代价

**全局代价矩阵把同一最优类别下的错误代价取了平均。用前 20% 的请求预测被平均掉的差异，能帮助缓存选到更好的配置吗？**

我们用 [S4-FIFO 论文](https://www.usenix.org/system/files/osdi26-xia.pdf) 和[作者发布的选参模型](https://huggingface.co/spaces/hxia7/s4fifo-api)研究这个问题。课程主线是经验风险最小化、多分类 Logistic Regression、岭回归与正则化，以及预测误差和决策代价的关系。

## 最新结果 · 2026-12-19

[训练量和来源构成](reports/size_shift/README.md) · [两种监督的混合](reports/shrinkage/README.md) · [改变训练来源](reports/source_stability/README.md) · [两种评价口径](reports/robust_mix/README.md) · [复跑与验证](docs/reproduce_transfer.md)

**给出每个场景的完整代价，能让 S4-FIFO 在新来源上选得更好吗？** 目前的答案取决于怎样给来源分配权重。按序列平均时，Tencent CBS 占约 82%。若先算每个来源的均值，再对十个来源取平均，它只占 10%。

基线 A 直接使用作者发布的 LightGBM 和全局代价矩阵。我们在 A 的风险评分上加一层[局部加权线性修正](docs/local_ridge.md)。V 训练时只给最优配置编号，再查询作者矩阵。W 训练时给出 18 项实际代价。轮流留出整个来源时，按序列平均，V 比 W 收益更高。按来源平均，V 比作者模型多损失 0.006649 个百分点，W 则少损失 0.001615 个百分点。

随后只用训练来源选择两种修正的混合比例，让两种口径中较小的收益尽可能大。按序列平均，原模型的 Regret 为 0.183640 个百分点，加入混合修正后降到 0.177508 个百分点。按来源平均也改善了 0.002241 个百分点。但每轮再去掉一个训练来源、重拟合修正层后，按来源平均变为恶化 0.000318 个百分点。**现有证据还不足以说明完整代价或混合规则能稳定改善跨来源选择。** 这些结果来自 3,285 条开发序列。只有新增修正层实行了来源隔离，作者权重的训练名单未知。

![两种评价方式下的配置选择收益及其对训练来源的敏感性](reports/robust_mix/transfer.png)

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
| [B6 · 分解 FIFO 权重](reports/weighting/README.md) | 归一化优势来自样本权重还是步长？ | 相对百分点训练的平均差距约一半来自步长，方向差异主要来自两档容量的权重变化。分解区间均跨零。 |
| [B7 · 筛选改选提议](reports/consensus/README.md) | 四个子模型都赞成，能避免严重误改吗？ | 拦下 62 次改选，9 次严重误改全部通过，另放弃 6 次至少改善 1 个百分点的机会。 |
| [B8 · 按容量细分监督](reports/capacity/README.md) | 类内差异有多少和容量有关？ | 按容量分组有助于估计代价，但改进集中在较少参与竞争的配置上，目前没有可靠的决策优势。 |
| [B9 · 加权回归](reports/local_ridge/README.md) | 回归误差集中到有竞争力的配置有用吗？ | 共用强度时，局部加权比等权回归平均改善 0.00574 个百分点。 |
| [B10 · 简化训练监督](reports/ridge_supervision/README.md) | 局部回归必须看到全部逐场景代价吗？ | 用类别均值也能改善原模型，没有确认完整标签的额外收益。 |
| [B11 · 整来源留出](reports/source_transfer/README.md) | 新增修正层能否迁移到其他来源？ | 完整监督的优势缩小。来源规模和工作负载构成会影响对比结论。 |
| [B12 · 作者矩阵对照](reports/matrix_control/README.md) | 只用最优编号和作者矩阵呢？ | 原矩阵标签下，局部加权在两种划分中都好于配置等权回归，效果因来源而异。 |
| [B13 · 全局与局部权重](reports/locality/README.md) | 固定降低少数配置的权重是否足够？ | 逐场景权重在五折下有额外收益，整来源留出时区间跨零。 |
| [B14 · 匹配训练规模](reports/size_shift/README.md) | 留出来源时，收益下降有多少来自训练数据减少？ | 在 Tencent CBS 上，固定训练量后，完整监督对训练来源构成更敏感。合并全部来源后证据变弱。 |
| [B15 · 混合两种修正](reports/shrinkage/README.md) | 将完整代价修正向作者矩阵方案收缩是否有用？ | 固定各一半优于完整监督，未稳定超过矩阵方案。允许连续比例只比二选一多改善 0.000097 个百分点。 |
| [B16 · 重新拟合](reports/source_stability/README.md) | 再删一个训练来源，收益能保留吗？ | 按序列平均仍优于作者模型，连续混合相对简单方案的增益区间跨零。 |
| [B17 · 两种评价口径](reports/robust_mix/README.md) | 选比例时兼顾序列和来源，能否同时改善？ | 主实验两边均改善。改变训练来源并重新拟合后，来源等权收益略为负。 |

**如何读数**　Regret 是相对同一场景下 18 个候选中最优者额外产生的未命中率，单位为百分点，越小越好。图里的收益等于对照 Regret 减去改法 Regret，正数表示改善。

## 数据与比较边界

论文目录中可匹配到公开二进制文件的 4,108 条序列全部参与回放，覆盖 [10 个来源](docs/source_counts.csv)。按来源在整条序列层面划分约 80% 开发、20% 测试。每条序列的两档容量始终同组。首轮和 B2 使用同一批 823 条测试序列，B3 在开发集内部做五折分析，B4 至 B10 沿用相同外折，比较内层选出的强度和固定强度。B11 至 B13 增加整来源留出验证。B14 至 B17 继续在开发集内控制训练规模、做嵌套来源验证并考察重拟合的影响。不同数据集的结果应分开理解。

作者的原始划分和发布权重的训练名单未能核实。本文把发布模型用作固定参照。原论文的对照结果、相同模型下监督信息的比较和本项目的开发集诊断各有不同的解释范围。

## 组员快速复核

```bash
git clone https://github.com/zilin6/cs282.git
cd cs282
python3 -B experiments/verify_cv.py
python3 -B experiments/verify_decisions.py
python3 -B experiments/verify_followups.py
python3 -B experiments/verify_weighted.py
python3 -B experiments/verify_size_shift.py
python3 -B experiments/verify_shrinkage.py
python3 -B experiments/verify_stability.py
python3 -B experiments/verify_robust.py
```

只需 Python 标准库，即可核对 6,570 个场景的折分、各组决策均值、配对统计和改选重合数。若要重新拟合，参见 [B14 至 B17 复跑说明](docs/reproduce_transfer.md)、[B9 至 B13 复跑说明](docs/reproduce_weighted.md)、[B6 至 B8 复跑说明](docs/reproduce_followups.md)、[B4 与 B5 复跑说明](docs/reproduce_decisions.md)、 [B3 复跑说明](docs/reproduce_cv.md) 和[首轮、B2 复跑说明](docs/historical_runs.md)。仓库公开代码、实验方案、图表和逐场景决策摘要。原始请求、完整特征标签、作者权重与本地环境未上传。

[研究代码](cost_information/full/) · [五折实验与复核脚本](experiments/) · [按提交查看进度](https://github.com/zilin6/cs282/commits/main/)
