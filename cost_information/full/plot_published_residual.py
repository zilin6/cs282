"""Paired correction benefits and harms, decomposed by capacity."""
import csv,json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
P=Path(__file__).resolve().parents[2]/'results/cost_information/full/published_residual'
assert hashlib.sha256((P/'summary.csv').read_bytes()).hexdigest()==json.loads((P/'scored.json').read_text())['files']['summary.csv']
with (P/'summary.csv').open() as fp:
    rows=[row for row in csv.DictReader(fp) if row['source']=='all']
fig=plt.figure(figsize=(13.8,5.5),facecolor='#ffffff')
ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1380);ax.set_ylim(0,550);ax.axis('off')
ink='#142C41';muted='#536879';green='#08776D';red='#B0462B';rule='#D5E0E7'
f=[FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc') for weight in ('Regular','Bold')]
def txt(x,y,s,size=12,col=ink,ha='left',bold=False):
    ax.text(x,y,s,fontsize=size,color=col,fontproperties=f[int(bold)],va='center',ha=ha)
def num(v):
    return ('+' if v>=0 else '−')+f'{abs(v):.4f}'
txt(44,501,'加入残差修正后，小缓存上的误选代价更高',21,ink,bold=True)
txt(44,455,'原始 S4-FIFO 与残差修正的配对比较    /    823 条测试序列，1,646 个缓存场景    /    单位为未命中率百分点',12.5,muted)
txt(44,387,'缓存容量',12,muted)
txt(199,387,'改选次数',12,muted,'center')
txt(530,387,'损失贡献',12,red,'center',True)
txt(831,387,'收益贡献',12,green,'center',True)
txt(1040,387,'净收益',12,muted,'center')
txt(1230,387,'95% 配对区间',12,muted,'center')
ax.plot([44,1336],[356,356],c=rule,lw=1)
ax.add_patch(Rectangle((31,263),1318,92,fc='#F1F6F9',ec='none'))
zero=740;scale=15000
ax.plot([zero,zero],[92,355],c='#879BAB',lw=1)
for i,(row,label) in enumerate(zip(rows,['总体','0.1%','10%'])):
    y=310-i*88
    txt(44,y,label,14,ink,bold=not i)
    txt(199,y,row['switches'],14,ink,'center',not i)
    lost=float(row['lost_pp']);save=float(row['saved_pp']);gain=float(row['gain_pp'])
    assert abs(save-lost-gain)<1e-10
    ax.add_patch(Rectangle((zero-scale*lost,y-13),scale*lost,26,fc=red,ec='none'))
    ax.add_patch(Rectangle((zero,y-13),scale*save,26,fc=green,ec='none'))
    txt(zero-scale*lost-11,y,num(-lost),12,red,'right')
    txt(zero+scale*save+11,y,num(save),12,green)
    txt(1040,y,num(gain),14,red if gain<0 else green,'center',True)
    txt(1230,y,'['+num(float(row['lo']))+', '+num(float(row['hi']))+']',12,ink,'center')
ax.plot([44,1336],[89,89],c=rule,lw=1)
txt(44,44,'每组的收益和损失均按该组全部场景取平均。净收益为原模型 Regret 减去修正后 Regret，正值表示改善。',12,muted)
fig.savefig(P/'paired.png',dpi=165)
fig.savefig(P/'paired.svg')

