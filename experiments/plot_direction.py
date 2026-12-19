"""Produce the research note's coverage and net-gain chart from the public files."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

D=Path(__file__).resolve().parents[1]/'reports'
def read(name):
    with (D/name).open() as f:
        return list(csv.DictReader(f))
def comparisons(stage):
    return {z['second']:z for z in read(stage+'/contrasts.csv') if z['scope']=='all' and z['first']=='A'}
cv=comparisons('strength')
b5=comparisons('direction')
reach={r['model']:int(r['reachable_high']) for r in read('direction/reach.csv')}
u=next(r for r in read('strength/coverage.csv') if r['model']=='U')
rows=[('B4','缩放类内残差',int(u['switches_on_baseline_ge1']),cv['P']),
      ('B5 · Q','平方误差方向',reach['Q'],b5['Q']),
      ('B5 · F','FIFO 归一化代价',reach['F'],b5['F']),
      ('B5 · P','逐样本百分点代价',reach['P'],b5['P']),
      ('B5 · K','按最优类别平均的代价',reach['K'],b5['K'])]
fig=plt.figure(figsize=(14.6,6.25),facecolor='white')
ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1460);ax.set_ylim(0,625);ax.axis('off')
ink='#152F43';sub='#466073';grid='#DCE5EB';sky='#9DBACD';blue='#23628B';green='#067966'
fonts=[]
for w in ('Regular','Bold'):
    path=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
    fonts.append(FontProperties(fname=path) if path.exists() else FontProperties(family='Noto Sans CJK SC'))
def label(x,y,text,size=12,col=ink,bold=False,align='left'):
    ax.text(x,y,text,fontsize=size,color=col,fontproperties=fonts[int(bold)],ha=align,va='center')
label(35,579,'能改动更多高代价决策，平均损失就会下降吗？',21,ink,True)
label(36,533,'3,285 条开发序列  /  五折外层评估  /  同一作者模型  /  高代价场景指原始 Regret 至少为 1 个百分点的 315 个场景',12.3,sub)
label(36,462,'修正方向',13,ink,True)
label(385,462,'高代价场景中的改选次数',13,ink,True)
label(916,462,'相对作者模型的净收益（百分点）',13,ink,True)
label(385,427,'浅色为可改选，深色为最终改选',11.7,sub)
label(916,427,'正值为改善，横线表示 95% 配对区间',11.7,sub)
ax.plot([35,1415],[402,402],lw=1,c=grid)
zero=1034
scale=38000
for tick in [-.003,0,.003,.006]:
    x=zero+scale*tick
    ax.plot([x,x],[111,402],ls='--' if tick==0 else '-',color=sub if tick==0 else grid,lw=1)
    label(x,89,f'{tick:+.3f}'.replace('-','−') if tick else '0',10.7,sub,False,'center')
for i,(code,title,limit,record) in enumerate(rows):
    y=369-i*56
    pick=int(record['changed_high_cost'])
    c=green if code=='B5 · P' else blue
    label(36,y,code,12.4,c,True)
    label(135,y,title,12.3,ink)
    for number,color,height in [(limit,sky,19),(pick,c,19)]:
        ax.add_patch(Rectangle((386,y-height/2),number*6.1,height,fc=color,ec='none'))
    label(700,y,f'{pick} / {limit}',12,ink,True)
    v,l,h=(float(record[k]) for k in ('gain_pp','lo','hi'))
    a=zero+l*scale;b=zero+h*scale
    ax.plot([a,b],[y,y],color=c,lw=2.2)
    ax.plot([a,b],[y,y],marker='|',mew=1.3,ms=11,ls='none',color=c)
    ax.scatter([zero+v*scale],[y],c=c,s=70,zorder=4)
    label(1418,y,f'{v:+.5f}'.replace('-','−'),12.4,c,True,'right')
ax.plot([35,1418],[111,111],color=grid,lw=1.)
label(36,39,'左图只统计原模型的高代价场景，右图按全部 6,570 个场景计算。B4 和 B5 的特征处理与尺度约束不同，跨阶段比较仅供描述。',11.7,sub)
fig.savefig(D/'direction'/'coverage.png',dpi=155)
