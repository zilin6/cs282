"""Plot fixed-prediction paired intervals, in absolute miss-rate percentage points."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]/'reports'
fonts = [FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
         for w in ('Regular', 'Bold')]
ink, sub, line = '#152F43', '#486073', '#DCE5EA'
colors = ['#00766C', '#765195']


def contrast(split, pair):
    if pair == 'VW':
        folder = ROOT/'matrix_control'
        folder = folder/'source' if split == 'source' else folder
    else:
        folder = ROOT/('recenter' if pair in ('PW', 'VX') else 'projection')/split
    with (folder/'effects.csv').open() as f:
        row, = [r for r in csv.DictReader(f) if r.get('scope', 'all') == 'all' and r['contrast'] == pair]
    return [float(row[k]) for k in ('gain_pp', 'lo', 'hi')]


fig = plt.figure(figsize=(14, 8.5), facecolor='white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1400), ylim=(0, 850))
ax.axis('off')


def label(x, y, s, size=12, color=ink, bold=False, ha='left'):
    ax.text(x, y, s, fontsize=size, fontproperties=fonts[int(bold)], color=color, ha=ha, va='center')


def loc(value):
    return 795+value*84500


label(35, 805, '实际代价与样本正确配对，能改善 S4-FIFO 的配置选择吗？', 20, bold=True)
label(36, 757, '每条序列等权  /  3,285 条开发序列  /  收益单位为未命中率百分点，正值表示改善', 12.4, sub)
for i, (x, name) in enumerate([(1020, '整来源留出'), (1212, '来源内五折')]):
    ax.scatter(x, 757, color=colors[i], marker='os'[i], s=48)
    label(x+17, 757, name, 12, colors[i], True)
labels = ['完整代价', '作者矩阵加组内偏差', '加偏差后再做约束投影']
for j, (title, pairs) in enumerate([
        ('比较一　同样的代价向量，正确配对比在组内打乱好多少？', ('PW', 'QX', 'NZ')),
        ('比较二　相对只用最优编号查作者矩阵的修正，多用了样本信息能再改善多少？', ('VW', 'VX', 'VZ'))]):
    y = 701-300*j
    ax.add_patch(Rectangle((30, y-22), 1338, 43, lw=0, fc='#EDF3F6'))
    label(43, y, title, 13, bold=True)
    label(1352, y, '平均收益', 12, sub, True, 'right')
    for k in range(-5, 5):
        x = loc(k/1000)
        ax.plot([x, x], [y-249, y-29], color='#748894' if not k else line, lw=1.3 if not k else .65)
        if j == 1 and k % 2 == 0:
            label(x, y-269, '0' if not k else f'{k/1000:+.3f}'.replace('-', '−'), 10.5, sub, ha='center')
    for r, pair in enumerate(pairs):
        mid = y-65-74*r
        label(43, mid, labels[r], 12.8, bold=r == 0)
        for i, split in enumerate(('source', 'fold')):
            mean, low, high = contrast(split, pair)
            yy = mid+13-26*i
            color = colors[i]
            ax.plot([loc(low), loc(high)], [yy, yy], color=color, lw=2, solid_capstyle='round')
            for edge in (low, high):
                ax.plot([loc(edge), loc(edge)], [yy-4.5, yy+4.5], color=color, lw=1.25)
            ax.scatter(loc(mean), yy, s=56, c=color, marker='os'[i], zorder=4, edgecolor='white', lw=.7)
            label(1353, yy, f'{mean:+.6f}'.replace('-', '−'), 11, color, True, 'right')
        ax.plot([35, 1366], [mid-37]*2, lw=.7, color=line)
label(36, 78, '点为配对平均收益，横线为按整条序列重抽 10,000 次得到的 95% 区间。两种划分使用同一批序列。', 12, sub)
label(36, 40, '打乱只发生在训练集内，按来源及两档容量的最优编号分组，每次交换整条序列的两行代价，重复 200 次。', 12, sub)
fig.savefig(ROOT/'projection'/'pairing.png', dpi=130)
