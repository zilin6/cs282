"""Compare per-trace and per-source gains before and after the training perturbation."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parents[1]/'reports/robust_mix'
with (root/'weighting.csv').open() as f:
    main = {r['model']: r for r in csv.DictReader(f)}
with (root/'stress/summary.csv').open() as f:
    stress = {r['contrast'][1]: r for r in csv.DictReader(f) if r['contrast'][0] == 'A'}

style = [FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
         for w in ('Regular', 'Bold')]
ink, sub, pos, neg, rule = '#132F45', '#465E70', '#007567', '#B3451F', '#D9E4E9'
fig = plt.figure(figsize=(15.2, 8.15), facecolor='white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1520), ylim=(0, 815))
ax.axis('off')


def label(x, y, text, size=12, color=ink, bold=False, align='left'):
    ax.text(x, y, text, fontsize=size, fontproperties=style[int(bold)], color=color,
            ha=align, va='center')


label(34, 771, '改变训练来源后，哪种修正仍能降低平均损失？', 21, ink, True)
label(35, 723, '相对作者原模型节省的未命中率百分点  /  3,285 条开发序列  /  每次完整留出一个来源评估', 13, sub)
for x, color, text in [(1175, pos, '改善'), (1325, neg, '恶化')]:
    ax.add_patch(Rectangle((x, 715), 16, 16, fc=color, lw=0))
    label(x+29, 723, text, 12.8, color, True)
centers = [510, 779, 1080, 1349]
for x, text in [(644, '用其余 9 个来源训练'), (1215, '再移除 1 个来源并重训')]:
    label(x, 662, text, 14.4, ink, True, 'center')
    ax.plot([x-260, x+260], [637, 637], color=rule, lw=1)
for i, x in enumerate(centers):
    label(x, 611, ['序列等权', '来源等权'][i % 2], 12.6, sub, True, 'center')
label(36, 611, '修正层的训练或选择方式', 12.6, sub, True)
methods = [('V','最优编号与作者矩阵'), ('W','逐场景完整代价'), ('H','两种修正各占一半'),
           ('T','按序列等权选比例'), ('S','按来源等权选比例'), ('R','让两种收益中较小者最大')]
for j, (name, text) in enumerate(methods):
    y = 547-76*j
    if name == 'R':
        ax.add_patch(Rectangle((31, y-38), 1455, 76, fc='#EDF5F8', lw=0))
    ax.plot([31, 1486], [y+38, y+38], color=rule, lw=.9)
    label(39, y, name, 14.5, ink, True)
    label(85, y, text, 13, ink, name == 'R')
    for i, x in enumerate(centers):
        metric = ('trace_gain', 'source_gain')[i % 2]
        value = float((main if i<2 else stress)[name][metric])
        color = pos if value>0 else neg
        label(x, y+10, f'{value:+.5f}'.replace('-', '−'), 12.7, color, True, 'center')
        line = value*16300
        ax.plot([x-114, x+114], [y-15, y-15], color=rule, lw=.85, zorder=0.9)
        ax.add_patch(Rectangle((x+min(line, 0), y-19), abs(line), 8, fc=color, lw=0))
        ax.plot([x, x], [y-22, y-8], color=sub, lw=.8)
ax.plot([31, 1486], [129, 129], color=rule, lw=1)
ax.plot([930, 930], [129, 684], color='#BBCFD8', lw=1.1)
label(35, 87, '序列等权时，Tencent CBS 占 82%。来源等权时，10 个来源各占 10%，最小的来源仅有 1 条序列。', 12.3, sub)
label(35, 48, '右侧对每个评价来源轮流移除其余 9 个来源之一，重新训练并选比例，再平均 9 次实际选择的损失。条形中线代表零。', 12.3, sub)
fig.savefig(root/'transfer.png', dpi=130)
