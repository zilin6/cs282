"""Rebuild the B8 figure from public action-level aggregates."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

folder = Path(__file__).resolve().parents[1] / 'reports/capacity'
with (folder/'actions.csv').open() as stream:
    rows = [r for r in csv.DictReader(stream) if r['unit'] == 'pp']
rows.sort(key=lambda r: -float(r['decrease']))
share = [100*float(r['share']) for r in rows]
counts = [int(r['top_two_count']) for r in rows]
slots = [100*x/sum(counts) for x in counts]
fig = plt.figure(figsize=(14.4, 7.2), facecolor='white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1440), ylim=(0, 720))
ax.axis('off')
fonts = [FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
         for w in ('Regular', 'Bold')]
ink, muted, amber, teal, grid = '#122E42', '#445F70', '#B25413', '#057864', '#DCE6EB'


def label(x, y, s, size=12, color=ink, bold=False, align='left'):
    ax.text(x, y, s, fontsize=size, fontproperties=fonts[int(bold)], color=color,
            ha=align, va='center')


label(38, 674, '代价估计改善最多的三个配置，很少进入原模型的前两名', 21, ink, True)
label(39, 626, '3,285 条开发序列  /  6,570 个场景  /  最优类别均值与分容量均值对比  /  训练代价按未命中率百分点计算', 12.6, muted)
ax.plot([38, 1400], [598, 598], color=grid)
x0, spacing = 170, 68
loc = [x0+j*spacing for j in range(18)]
for y, values, step, desc, note, color in (
    (360, share, 10, '各配置占全部平方误差降幅的比例',
     f'配置 5、11、16 合计 {sum(share[:3]):.2f}%', '#396886'),
    (104, slots, 5, '各配置在原模型风险最低的两个候选中出现的比例',
     f'这三个配置仅占 {sum(slots[:3]):.2f}%  ·  {sum(counts[:3])} / {sum(counts):,} 次', teal),
):
    label(40, y+199, desc, 14, ink, True)
    label(1394, y+199, note, 13.7, amber, True, 'right')
    ax.add_patch(Rectangle((x0-34, y), spacing*3, 158, facecolor='#FFF2E4', lw=0))
    for k in range(5):
        pos = y+k*39
        ax.plot([x0-34, loc[-1]+34], [pos, pos], color=grid, lw=1)
        label(x0-53, pos, f'{k*step}%', 10.3, muted, False, 'right')
    for j, value in enumerate(values):
        height = value*39/step
        x = loc[j]
        bar = amber if j < 3 else color
        ax.add_patch(Rectangle((x-19, y), 38, height, facecolor=bar, lw=0))
        if j < 3:
            text = f'{value:.1f}%' if step == 10 else f'{value:.2f}%'
            label(x, y+height+(22 if step==10 and j==0 else 13), text, 10.5, bar, True, 'center')
        label(x, y-20, rows[j]['action'], 11.2, amber if j<3 else muted, True, 'center')
    label(40, y-20, '配置编号', 10.5, muted)
label(39, 32, '上图使用真实最优类别作诊断，统计 18 项中心化代价的折外平方误差。下图按作者冻结风险排序，每个场景计入两个候选。', 11.7, muted)
fig.savefig(folder/'capacity.png', dpi=140)
