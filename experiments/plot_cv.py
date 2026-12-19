"""Regenerate the CV forest plot. Dependencies: Matplotlib and Noto Sans CJK."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

root=Path(__file__).resolve().parents[1]/'reports/cv'
with (root/'contrasts.csv').open() as f:
    pairs={r['first']+r['second']:r for r in csv.DictReader(f) if r['scope']=='all'}
series=[('AB','仅加截距'),('AC','仅加特征项'),('AD','完整残差'),
        ('AU','仅加类内差异'),('AV','仅加矩阵差异'),
        ('BD','在截距上加入特征项'),('VD','在矩阵差异上加入类内差异')]
ink='#142C41'
secondary='#50677C'
rust='#AD482C'
blue='#2B6484'
fig=plt.figure(figsize=(13.3,6.6),facecolor='white')
ax=fig.add_axes([0,0,1,1])
ax.set_xlim(0,1330)
ax.set_ylim(0,660)
ax.axis('off')
font=[FontProperties(family='Noto Sans CJK JP',weight=w) for w in ('normal','bold')]
for i,key in enumerate(['Regular','Bold']):
    path=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-'+key+'.ttc')
    if path.exists():
        font[i]=FontProperties(fname=path)
def text(x,y,s,size=12,col=ink,b=False,ha='left'):
    ax.text(x,y,s,fontsize=size,color=col,fontproperties=font[int(b)],ha=ha,va='center')
def coord(x):
    return 946+31500*x
def num(x):
    return ('+' if x>=0 else '−')+f'{abs(x):.5f}'
text(37,610,'冻结作者模型后，哪些修正改善了选参？',21,ink,True)
text(37,563,'开发集五折交叉验证   /   3,285 条序列   /   正值表示平均额外未命中率降低，横线为配对 95% 区间',12.5,secondary)
for x,lab in [(38,'比较'),(146,'对原有决策的改动'),(1084,'净收益'),(1240,'改选次数')]:
    text(x,502,lab,12,secondary,False,'left' if x<1000 else 'center')
text(731,502,'平均收益（百分点）',12,secondary,False,'center')
for y in (478,224,109):
    ax.plot([38,1292],[y,y],color='#D9E3E9',lw=1)
for x in (-.015,-.010,-.005,0):
    ax.plot([coord(x)]*2,[109,478],lw=1.25 if x==0 else .9,
            color='#617E92' if x==0 else '#E0E9ED',ls='--' if x==0 else '-')
    text(coord(x),86,'0' if x==0 else f'{x:.3f}'.replace('-','−'),10.8,secondary,False,'center')
for (key,label),y in zip(series,(451,402,353,304,255,191,139)):
    row=pairs[key]
    mean,lo,hi=[float(row[k]) for k in ('gain_pp','lo','hi')]
    col=rust if hi<0 else blue
    text(38,y,key[0]+' → '+key[1],12.5,ink,True)
    text(146,y,label,12.1)
    ax.plot([coord(lo),coord(hi)],[y,y],lw=2.3,c=col)
    ax.plot([coord(lo),coord(hi)],[y,y],marker='|',ms=11,mew=1.3,c=col,ls='none')
    ax.scatter([coord(mean)],[y],s=72,c=col,zorder=4)
    text(1084,y,num(mean),12.4,col,True,'center')
    text(1240,y,row['changes'],12.5,ink,False,'center')
text(38,37,'A 为作者发布模型。每条序列的两档容量等权，按整条序列重抽 10,000 次。下方两行单独检验新增修正项的作用。',11.7,secondary)
fig.savefig(root/'gains.png',dpi=160)
