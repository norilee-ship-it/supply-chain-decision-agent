"""Generate the bilingual README figure from published validation aggregates."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = pd.read_csv(ROOT/'reports/ml/scores.csv')
    scores = rows[rows.分组 == '全期'].set_index(['路线','模型'])
    q = pd.read_csv(ROOT/'reports/optimization/quantiles.csv')
    q = q[(q.h == 1) & (q.period == '全部') & q.model.str.startswith('Q')]
    labels = ['1h direct', '4h direct', '4h to 1h']
    routes = ['小时直预测', '四小时直预测', '四小时按历史拆分']
    refs = ['M2','M0','M0']
    navy, teal, rust = '#163953','#00766a','#b94b2c'
    fig, (ax, right) = plt.subplots(1,2,figsize=(12,4.3))
    fig.subplots_adjust(left=.105,right=.96,top=.73,bottom=.19,wspace=.38)
    fig.text(.035,.89,'Next-day order forecasts',fontsize=19,color=navy,weight='bold')
    fig.text(.035,.82,'Olist   /   April–May 2018 validation   /   61 days   /   13,812 orders',fontsize=11,color=navy)
    for a in (ax,right):
        a.spines[:].set_visible(False)
        a.tick_params(length=0,colors=navy,pad=6)
        a.grid(axis='x',color='#e0e9ed')
        a.set_axisbelow(True)
    for i,(color,name) in enumerate([(navy,'Baseline'),(teal,'LightGBM M6')]):
        vals=[scores.loc[(route,ref if i==0 else 'M6'),'WAPE'] for route,ref in zip(routes,refs)]
        bars=ax.barh(np.arange(3)+(i-.5)*.35,vals,height=.3,color=color,label=name)
        ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=9,color=navy)
    ax.set(yticks=range(3),yticklabels=labels,xlim=(0,43),xticks=range(0,41,10))
    ax.invert_yaxis()
    ax.set_title('WAPE by evaluation window (%)',loc='left',color=navy,weight='bold')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False,ncol=2,fontsize=9)
    right.plot(q.Bias,q.峰时欠预测率,marker='o',lw=2,color=rust)
    for row in q.itertuples():
        right.annotate(row.model,(row.Bias,row.峰时欠预测率),xytext=(6,6),textcoords='offset points',color=navy)
    right.set(xlim=(-6,58),ylim=(0,30),xticks=range(0,51,10))
    right.set_title('Hourly peak shortfall (%)',loc='left',color=navy,weight='bold')
    right.set_xlabel('Total forecast bias (%)',color=navy,labelpad=9)
    fig.savefig(ROOT/'docs/validation.png',dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
