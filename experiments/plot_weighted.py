"""B12/B13 decision gains from the public tables. Positive values are better."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

root = Path(__file__).resolve().parents[1]/'reports'


def get(folder, mode, pair):
    with (root/folder/mode/'effects.csv').open() as stream:
        row = next(r for r in csv.DictReader(stream) if r['contrast'] == pair)
    return [float(row[k]) for k in ('gain_pp', 'lo', 'hi')]


style = [FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
         for w in ('Regular', 'Bold')]
ink, muted, teal, blue, grid = '#133049', '#486276', '#007362', '#2D5C9B', '#DEE7ED'
fig = plt.figure(figsize=(14.4, 7.3), facecolor='white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1440), ylim=(0, 730))
ax.axis('off')


def label(x, y, text, size=12, color=ink, bold=False, align='left'):
    ax.text(x, y, text, ha=align, va='center', fontproperties=style[int(bold)],
            fontsize=size, color=color)


def number(x, digits=5):
    return f'{x:+.{digits}f}'.replace('-', '−') if x else '0'


label(36, 684, '修正 S4-FIFO 时，改变回归权重和增加监督信息分别有多大帮助？', 20.5, ink, True)
label(37, 638, '3,285 条开发序列，固定步长为 1。点表示平均 Regret 的减少量，横线表示整序列配对重抽的 95% 区间。', 12.8, muted)
for x, name, color, marker in [(40, '来源内五折', teal, 'o'), (221, '整来源留出', blue, 'D')]:
    ax.plot(x+6, 588, marker=marker, color=color, ms=7)
    label(x+24, 588, name, 12.3, color, True)
label(416, 588, '收益（未命中率百分点）', 12.3, ink, True)
label(1168, 588, '估计值与区间', 12.3, ink, True)
zero, scale = 655, 31700
for t in [-.006, -.003, 0., .003, .006, .009, .012, .015]:
    xx = zero + scale*t
    ax.plot([xx, xx], [121, 560], color=muted if not t else grid,
            lw=1.1, ls='--' if not t else '-')
    label(xx, 98, number(t, 3), 10.5, muted, False, 'center')
for i, (pair, title, note) in enumerate([
    ('AV', '作者模型 → 加入局部加权修正', '训练只需最优编号和作者矩阵'),
    ('MV', '等权回归 → 局部加权回归', '两边都用最优编号和作者矩阵'),
    ('KV', '全局配置权重 → 局部配置权重', '两边的场景总权重相同'),
    ('VW', '最优编号与作者矩阵 → 完整代价', '两边都用局部加权回归')]):
    y = 505-i*110
    ax.plot([36, 1404], [y+55, y+55], color=grid, lw=1)
    label(37, y+17, title, 13, ink, True)
    label(37, y-18, note, 11.6, muted)
    table = 'locality' if pair == 'KV' else 'matrix_control'
    for dy, mode, color, marker in [(18, '', teal, 'o'), (-18, 'source', blue, 'D')]:
        mean, lo, hi = get(table, mode, pair)
        l, m, u = [zero + scale*x for x in (lo, mean, hi)]
        at = y+dy
        ax.plot([l, u], [at, at], color=color, lw=2)
        for x in (l, u):
            ax.plot([x, x], [at-5, at+5], color=color, lw=1.45)
        ax.plot(m, at, marker=marker, color=color, ms=7.4, mec='white', mew=.8)
        label(1168, at, number(mean), 11.1, color, True)
        label(1250, at, f'[{number(lo)}, {number(hi)}]', 10.3, muted)
ax.plot([36, 1404], [120, 120], color=grid)
label(37, 44, '正值表示右侧方法更好。按序列等权，Tencent CBS 占 82%。整来源留出只约束新增修正层，作者模型的训练名单未知。', 11.9, muted)
fig.savefig(root/'matrix_control'/'weighted.png', dpi=130)
