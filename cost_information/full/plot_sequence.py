"""Project figure using the scored holdout and the prespecified matched contrasts."""
import csv, json, hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter

P=Path(__file__).resolve().parents[2]/'results/cost_information/full/sequence'
H=P/'holdout'
assert json.loads((P/'audit.json').read_text())['score_manifest']==hashlib.sha256((H/'score_manifest.json').read_bytes()).hexdigest()
def table(file):
    with (H/file).open(newline='') as fp:return list(csv.DictReader(fp))
def fp(bold=False):
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc')
def txt(ax,x,y,s,sz=12,weight=False,color='#142C41',align='left'):
    ax.text(x,y,s,transform=ax.transAxes,fontsize=sz,fontproperties=fp(weight),color=color,ha=align,va='center')
summary={v['model']:float(v['mean_pp'])for v in table('summary.csv')if v['scope']=='all'}
matched={v['contrast']:v for v in table('residual_and_ridge/contrasts.csv')if v['scope']=='all'}
soft=next(v for v in table('softmax/contrasts.csv') if v['source']=='all'and v['ratio']=='both'and v['first']=='class_cost'and v['second']=='full_cost')
data=[matched['residual'],soft,matched['ridge_information']]
fig=plt.figure(figsize=(14.6,6.1),facecolor='white')
a,b=fig.add_axes([.147,.208,.322,.54]),fig.add_axes([.640,.208,.328,.54])
main='#173954';second='#536879';teal='#087A71';red='#B54931';sky='#3977A3'
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True);ax.xaxis.grid(True,color='#E4EAF0',lw=.9)
    ax.tick_params(axis='x',colors=second,labelsize=11,length=0,pad=9)
    ax.tick_params(axis='y',labelleft=False,length=0)
txt(a,-.38,1.32,'同一测试集上的决策质量',17,True)
txt(a,-.38,1.17,'平均额外未命中率（百分点）  ·  越低越好',12,False,second)
models=[('published','作者发布模型'),('linear','线性分类 + 矩阵'),('linear_residual','残差学习'),('soft_full','代价敏感 Softmax'),('direct_ridge','完整代价回归')]
a.set(xlim=(0,.525),ylim=(-.5,4.5),xticks=[0,.1,.2,.3,.4,.5])
for i,(k,lab) in enumerate(models):
    v=summary[k];y=4-i
    a.barh(y,v,height=.51,color=[main,'#A4B6C5',sky,sky,sky][i])
    txt(a,-.03,(y+.5)/5,lab,12,False,main,'right')
    a.text(v+.009,y,f'{v:.4f}',fontsize=11.5,va='center',color=main)
txt(b,-.37,1.32,'各自对照下的收益与 95% 区间',17,True)
txt(b,-.37,1.17,'对照减去改法（百分点）  ·  正值代表改善',12,False,second)
b.set(xlim=(-.105,.044),ylim=(-.52,2.53),xticks=[-.10,-.075,-.05,-.025,0,.025])
b.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
b.axvline(0,color=main,ls='--',lw=1.15)
for i,(r,name) in enumerate(zip(data,['加残差修正','Softmax 逐条代价','岭回归逐条代价'])):
    y=2-i;est,lo,hi=(float(r[k])for k in ('gain_pp','lo','hi'))
    color=teal if lo>0 else red if hi<0 else second
    b.errorbar(est,y,xerr=[[est-lo],[hi-est]],fmt='o',ms=7,color=color,capsize=6,elinewidth=2.4,capthick=1.5)
    txt(b,-.03,(y+.52)/3.05,name,12,False,main,'right')
    b.text(est,y+.215,f'{est:+.4f}',fontsize=12,weight='bold',color=color,ha='center',va='center',
           bbox=dict(facecolor='white',edgecolor='none',pad=1.2))
fig.text(.024,.046,'823 条完整序列，每条两档容量等权。右图固定各自的比较条件，按序列配对重抽 10,000 次。Softmax 的主模型和配对实验采用不同的正则选择规则。',
     fontproperties=fp(),fontsize=11.5,color=second)
fig.savefig(P/'results.png',dpi=175)
fig.savefig(P/'results.svg',format='svg')
