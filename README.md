# CS282 · S4-FIFO 的配置选择与样本级代价

**全局代价矩阵把同一最优类别下的错误代价取了平均。用前 20% 的请求预测被平均掉的差异，能帮助缓存选到更好的配置吗？**

我们用 [S4-FIFO 论文](https://www.usenix.org/system/files/osdi26-xia.pdf) 和[作者发布的选参模型](https://huggingface.co/spaces/hxia7/s4fifo-api)研究这个问题。课程主线是经验风险最小化、多分类 Logistic Regression、岭回归与正则化，以及预测误差和决策代价的关系。

## 最新结果 · 2026-12-19

[稳定性筛选](reports/selective/README.md) · [样本与代价配对](reports/alignment/README.md) · [保留作者矩阵的组均值](reports/recenter/README.md) · [约束投影](reports/projection/README.md) · [复跑说明](docs/reproduce_pairing.md)

**模型能用到被全局均值掩盖的样本差异，但尚未证明这部分信息可以稳定改善配置选择。** 本轮把两个问题分开检验。

1. **前缀特征与实际代价的对应关系有价值吗？** 在同一来源、两档容量各自最优编号相同的序列之间，交换成对的训练代价向量。最优编号和组内代价分布都不变。相对 200 次打乱的平均结果，真实配对在两种划分下都降低了加权回归误差。按实际选择计算，整来源留出时平均改善 0.001861 个百分点，来源内五折则恶化 0.000486 个百分点，后者的区间跨零。
2. **保留作者矩阵，只补回组内偏差，可以进一步改善吗？** 直接使用发布的 LightGBM 和全局矩阵得到基线 A。我们在 A 上训练同一层[加权岭回归修正](docs/local_ridge.md)，V 只用最优编号查询矩阵，X 在矩阵列上加回样本偏差，Z 进一步确保原最优配置仍是最优之一。整来源留出时，四者的平均 Regret 依次为 0.183640、0.178758、0.178566、0.178793 个百分点。X、Z 相对 V 的增益区间都跨零。

以上均为按序列平均的开发结果，共 3,285 条完整序列。Tencent CBS 占约 82%。若让 10 个来源各占 10%，整来源留出时 V、X、Z 均落后于 A，详见[评价口径与训练来源](reports/robust_mix/README.md)和[本轮对照](reports/projection/README.md)。只有新修正层实行来源隔离，作者权重的训练名单未知。

![真实配对的价值及相对只用最优编号修正的增益](reports/projection/pairing.png)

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
| [B18 · 稳定性筛选](reports/selective/README.md) | 九个训练子集都同意时采用完整监督，能选中更合适的场景吗？ | 205 次分歧接受 43 次，未能超过同来源等采用量的随机选择。 |
| [B19 · 同组内打乱](reports/alignment/README.md) | 保持最优类别和代价分布，样本与代价正确配对有何价值？ | 两种划分下回归误差均下降，按序列平均的决策收益只在整来源留出时为正。 |
| [B20 · 分离组内偏差](reports/recenter/README.md) | 只给作者矩阵加回组内偏差，有额外收益吗？ | 整来源留出相对矩阵修正改善 0.000192 个百分点，区间跨零。部分目标改变了原最优配置。 |
| [B21 · 约束最小二乘](reports/projection/README.md) | 保留原最优配置和组均值后呢？ | 消除了最优配置与目标之间的矛盾，未观察到稳定的额外选择收益。 |

**如何读数**　Regret 是相对同一场景下 18 个候选中最优者额外产生的未命中率，单位为百分点，越小越好。图里的收益等于对照 Regret 减去改法 Regret，正数表示改善。

## 数据与比较边界

论文目录中可匹配到公开二进制文件的 4,108 条序列全部参与回放，覆盖 [10 个来源](docs/source_counts.csv)。按来源在整条序列层面划分约 80% 开发、20% 测试。每条序列的两档容量始终同组。首轮和 B2 使用同一批 823 条测试序列，B3 在开发集内部做五折分析，B4 至 B10 沿用相同外折，比较内层选出的强度和固定强度。B11 至 B13 增加整来源留出验证。B14 至 B17 继续在开发集内控制训练规模、做嵌套来源验证并考察重拟合的影响。B18 至 B21 在原开发集内检查分歧筛选、打乱配对和训练目标约束。不同数据集的结果应分开理解。

作者的原始划分和发布权重的训练名单未能核实。本文把发布模型用作固定参照。原论文的对照结果、相同模型下监督信息的比较和本项目的开发集诊断各有不同的解释范围。

## 从新克隆重跑开发集实验

仓库根目录的 [development_inputs.npz](development_inputs.npz) 包含 3,285 条开发序列、两档容量，共 6,570 个场景。[字段说明](docs/reproduce_cv.md)解释前缀特征、真实代价和作者模型的冻结评分。B3 至 B11 及 B19 可以直接使用该文件。B12 至 B18、B20 和 B21 还要用作者的 18 × 18 代价矩阵。

下面以汇报中的矩阵对照实验 B12 为例。在仓库根目录和独立的 Python 环境运行。项目复跑使用 Python 3.14。准备脚本先核对开发集，再从作者的固定版本下载 2,720 字节的矩阵并核对 SHA-256。已有矩阵时只做本地校验。无需运行 LightGBM。

```bash
python3 -m pip install numpy==2.4.6 scipy==1.18.1
python3 -B scripts/prepare_inputs.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B experiments/matrix_control.py development_inputs.npz --matrix upstream/hf-s4fifo/cost_matrix.npy --out results/recheck_b12 --jobs 4
```

将新生成的 `results/recheck_b12/source/effects.csv` 和[仓库里的整来源留出结果](reports/matrix_control/source/effects.csv)对照。再次运行请指定新的输出目录。离线准备步骤见[矩阵说明](docs/reproduce_weighted.md)。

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
python3 -B experiments/verify_selective.py
python3 -B experiments/verify_alignment.py
python3 -B experiments/verify_recenter.py
python3 -B experiments/verify_projection.py
```

只需 Python 标准库，即可核对 6,570 个场景的折分、各组决策均值、配对统计和改选重合数。若要重新拟合，参见 [B18 至 B21 复跑说明](docs/reproduce_pairing.md)、[B14 至 B17 复跑说明](docs/reproduce_transfer.md)、[B9 至 B13 复跑说明](docs/reproduce_weighted.md)、[B6 至 B8 复跑说明](docs/reproduce_followups.md)、[B4 与 B5 复跑说明](docs/reproduce_decisions.md)、 [B3 复跑说明](docs/reproduce_cv.md) 和[首轮、B2 复跑说明](docs/historical_runs.md)。开发集归档不含原始请求、823 条早期测试序列或作者权重。首轮和 B2 涉及早期测试集，完整重跑还需要[历史输入清单](docs/historical_runs.md)中的文件。

[研究代码](cost_information/full/) · [五折实验与复核脚本](experiments/) · [按提交查看进度](https://github.com/zilin6/cs282/commits/main/)
