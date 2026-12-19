# CS282 · S4-FIFO 的配置选择与样本级代价

我们研究一个问题。把一条缓存序列上 18 个候选配置的代价压缩为最优类别，再用全局矩阵估计错误代价，会损失多少能改善决策的信息？

研究基于 [S4-FIFO 论文](https://www.usenix.org/system/files/osdi26-xia.pdf) 和[作者发布的选参模型](https://huggingface.co/spaces/hxia7/s4fifo-api)。关注建模、损失函数与配置选择质量。
