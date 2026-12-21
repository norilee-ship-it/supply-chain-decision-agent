"""阶段 2.1：需求时间序列探索。项目根目录执行 python -m src.eda。
所有统计量仅来自训练段。这里的整日统计、未来块总量都不能直接作为特征。
"""
from pathlib import Path
import base64
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/eda'
OUT.mkdir(exist_ok=True,parents=True)
sns.set_theme(style='whitegrid',font='Microsoft YaHei')
mpl.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
 'grid.color':'#e2eaee','axes.titleweight':'bold','axes.titlepad':12,'axes.labelcolor':'#274359'})
blue,teal,orange='#264e76','#007d79','#cf592f'
week=['周一','周二','周三','周四','周五','周六','周日']
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=160,facecolor='white',bbox_inches='tight')
    plt.close(fig)

def load(h):
    # 切分在前，计算分位数和均值在后。保留预热期用于描述原始过程。
    f=pd.read_csv(ROOT/f'data/processed/demand_{h}h.csv',parse_dates=['start'])
    x=f.loc[f.split.eq('train')].set_index('start').orders
    expected=pd.date_range('2017-02-01','2018-04-01',inclusive='left',freq=f'{h}h')
    assert x.index.equals(expected) and x.notna().all() and x.ge(0).all()
    return x

def stats(x):
    return [len(x),x.sum(),x.mean(),x.std(),x.std()/x.mean(),x.var()/x.mean(),
            x.eq(0).sum(),100*x.eq(0).mean(),*x.quantile([.25,.5,.75,.9,.95,.99]),x.max(),x.skew()]

def export(df,name):
    df.to_csv(OUT/(name+'.csv'),encoding='utf-8-sig',float_format='%.6f')
    return df

a,b=load(1),load(4)
assert a.resample('4h').sum().equals(b) and a.sum()==65509
daily=a.resample('D').sum()
summary=export(pd.DataFrame([stats(s) for s in [a,b,daily]],index=['1小时','4小时','每日'],
 columns='窗口数 总单量 均值 标准差 变异系数 方差均值比 零值数 零值率% P25 P50 P75 P90 P95 P99 最大值 偏度'.split()),'summary')
# 按日均而非月总量比较趋势，避免月份长度造成的机械差异。
month=export(daily.resample('MS').agg(['size','sum','mean','std','max']),'monthly')
fig,ax=plt.subplots(figsize=(12,3.7),layout='constrained')
ax.plot(daily,color='#a8bdce',lw=1,label='每日订单量')
ax.plot(daily.rolling(28).mean(),color=teal,lw=2.3,label='过去 28 日均值（含当日）')
for t,y in daily.nlargest(2).items():
    ax.scatter(t,y,color=orange)
    ax.annotate(f'{t:%m-%d}  {y} 单',(t,y),xytext=(-85,6),textcoords='offset points',color=orange)
ax.set(ylabel='单 / 日',ylim=(0,daily.max()*1.17))
ax.legend(loc='upper left');save(fig,'01_trend')
# 计数分布使用全部观测绘制经验累积分布，长尾用 log(1+x) 形式显示。
fig,axes=plt.subplots(1,2,figsize=(12,3.8),layout='constrained')
for ax,s,name,col in zip(axes,[a,b],['1 小时','4 小时'],[teal,blue]):
    xs=np.sort(s)
    ax.step(xs,100*np.arange(1,len(xs)+1)/len(xs),where='post',color=col,lw=2)
    ax.set_xscale('symlog',linthresh=5)
    ticks=[v for v in [0,1,3,5,10,20,50,100,200,300] if v<=s.max()]
    ax.set_xticks(ticks,ticks)
    ax.set(title=name+'需求分布',xlabel='窗口订单量（5 单以上为对数轴）',ylabel='不超过该单量的窗口占比 %',ylim=(0,106))
    ax.axvline(s.quantile(.95),ls='--',color=orange)
    ax.text(.96,.14,f'零值 {s.eq(0).mean():.1%}   P95 {s.quantile(.95):.1f}',transform=ax.transAxes,ha='right')
save(fig,'02_distribution')
# 用实际时间戳分组，避免将周末与工作日的作息差异平均掉。
fig,axes=plt.subplots(2,1,figsize=(12,7.5),layout='constrained')
for ax,s,h in zip(axes,[a,b],[1,4]):
    m=s.groupby([s.index.day_of_week,s.index.hour]).mean().unstack()
    m.index=week
    export(m,f'weekday_{h}h')
    sns.heatmap(m,ax=ax,cmap=sns.light_palette(teal,as_cmap=True),annot=True,fmt='.1f',
        annot_kws={'fontsize':8 if h==1 else 10},linewidths=.3,cbar=False)
    ax.set(title=f'{h} 小时需求均值（单 / 窗口）',ylabel='',xlabel='起始小时')
    ax.tick_params(axis='y',rotation=0)
save(fig,'03_weekday')
fig,axes=plt.subplots(1,2,figsize=(12,3.8),layout='constrained')
for ax,s,h in zip(axes,[a,b],[1,4]):
    u=s.groupby(s.index.hour).agg(['mean','median',lambda x:x.quantile(.95)])
    u.columns=['mean','median','p95']
    u['zero_rate']=s.eq(0).groupby(s.index.hour).mean()
    export(u,f'period_{h}h')
    for field,label,color in [('p95','P95',orange),('mean','均值',teal),('median','中位数',blue)]:
        ax.plot(u.index,u[field],color=color,label=label,marker='.',lw=2)
    ax.set(title=f'{h} 小时需求的峰谷',xlabel='起始小时',ylabel='单 / 窗口',xticks=u.index[::2 if h==1 else 1])
    ax.legend(fontsize=9)
save(fig,'04_peaks')
# 自相关使用相同物理时长。与上周同时段作差，观察去除部分周期和趋势后的关联。
fig,axes=plt.subplots(2,1,figsize=(12,5.8),layout='constrained')
for ax,s,h in zip(axes,[a,b],[1,4]):
    diff=s.diff(168//h)
    lags=range(1,336//h+1)
    ac=export(pd.DataFrame([(k*h,s.autocorr(k),diff.autocorr(k)) for k in lags],
                 columns=['hours','raw','weekly_diff']).set_index('hours'),f'acf_{h}h')
    ax.plot(ac.index,ac.raw,color=blue,label='原序列')
    ax.plot(ac.index,ac.weekly_diff,color=teal,label='周差分')
    ax.set(xticks=range(0,337,24),ylabel='相关系数',xlabel='滞后小时',title=f'{h} 小时序列')
    ax.legend(ncol=2,fontsize=8,loc='lower right')
    print(h,ac.loc[[24,168,336]].round(3))
save(fig,'05_acf')
# 以下用真实四小时总量做事后诊断，隔离均分造成的形状损失，不是预测回测。
mat=a.values.reshape(-1,4)
blocks=pd.DataFrame({'total':mat.sum(1),'peak':mat.max(1),'flat':mat.mean(1)},index=b.index)
blocks['gap']=blocks.peak-blocks.flat
blocks['abs_error']=abs(mat-mat.mean(1,keepdims=True)).mean(1)
blocks['peak_share']=blocks.peak/blocks.total.replace(0,np.nan)
grp=export(blocks.groupby(blocks.index.hour).agg(mean_gap=('gap','mean'),median_share=('peak_share','median'),mae=('abs_error','mean')),'shape')
fig,axes=plt.subplots(1,2,figsize=(12,3.8),layout='constrained')
axes[0].bar(grp.index.astype(str),grp.mean_gap,color=teal)
axes[0].set(title='按块起始小时比较峰值低估',ylabel='实际块内峰值 − 均分量（单）',xlabel='起始小时')
peak=blocks.gap.idxmax()
sub=a.loc[peak:peak+pd.Timedelta(hours=3)]
axes[1].bar(sub.index.strftime('%H:%M'),sub,color=blue,label='实际需求')
axes[1].axhline(sub.mean(),ls='--',color=orange,label='已知总量后均分')
axes[1].set(title=f'低估最大的时间块  {peak:%Y-%m-%d}',ylabel='单 / 小时')
axes[1].legend(fontsize=8)
save(fig,'06_shape')
export(blocks.nlargest(20,'gap'),'peak_cases')
print(summary.round(3).T,month['mean'].round(1),daily.groupby(daily.index.day_of_week).mean(),daily.nlargest(3))
print(grp,peak,sub,blocks.abs_error.sum()*4/a.sum(),blocks.peak_share.median())
print(a.groupby(a.index.hour).mean().nlargest(3),b.groupby(b.index.hour).mean(),a.nlargest(3))
# 隔离“分配形状”的误差。每块总量是事后真值，仅用于诊断。
# shift(1) 后滚动：只看前八个同星期、同起始小时，不使用本周的目标块。
profile=pd.DataFrame(mat,index=b.index)
hist=profile.groupby([b.index.day_of_week,b.index.hour]).transform(
    lambda col:col.shift(1).rolling(8,min_periods=8).sum())
weights=(hist+1).div(hist.sum(axis=1)+4,axis=0)
ready=~pd.read_csv(ROOT/'data/processed/demand_4h.csv').query("split=='train'").warmup.to_numpy()
assert weights[ready].notna().all().all() and np.allclose(weights[ready].sum(axis=1),1)
est=weights.mul(b,axis=0)
assert np.allclose(est.loc[ready].sum(axis=1),b.loc[ready])
rows=[]
def evaluate(label,mask):
    actual=mat[mask]
    for strategy,pred in [('均分',np.repeat(actual.mean(axis=1,keepdims=True),4,axis=1)),('历史比例',est.values[mask])]:
        errors=np.abs(pred-actual)
        high=actual>15
        rows.append([label,strategy,len(actual),actual.sum(),errors.mean(),100*errors.sum()/actual.sum(),
                     100*np.maximum(actual-pred,0)[high].sum()/actual[high].sum()])
evaluate('完整预热后',ready)
evaluate('去除最高日',ready & (b.index.normalize()!=daily.idxmax()))
evaluate('去除最高周',ready & (b.index.to_period('W')!=daily.idxmax().to_period('W')))
for k in range(0,24,4):
    evaluate(f'{k:02}:00',ready & (b.index.hour==k))
cmp=export(pd.DataFrame(rows,columns='分组 方法 块数 订单量 MAE WAPE 峰时欠预测率'.split()).set_index(['分组','方法']),'disaggregation')
print(cmp.round(2))
fig,ax=plt.subplots(figsize=(11,3.4),layout='constrained')
w=cmp.WAPE.unstack().loc[[f'{k:02}:00' for k in range(0,24,4)]]
w.plot.bar(ax=ax,color=[teal,blue],rot=0)
ax.set(ylabel='小时 WAPE (%)',xlabel='四小时块起点',title='给定相同真实块总量，两种分配方法的误差')
ax.legend(loc='upper right',ncol=2)
save(fig,'07_compare')
# 用配置枚举班次数，得到预算下的理论上限。没有模拟队列或实际到岗情况。
import json
config=json.loads((ROOT/'configs/scenarios.json').read_text(encoding='utf-8-sig'))
base=config['base']
reg,temp=config['shifts']['regular'],config['shifts']['temp']
capacity=max((i*(reg['duration']-len(reg['break_offsets']))+j*temp['duration'])*base['productivity']
    for i in range(base['regular_cap']+1) for j in range(base['temp_cap']+1)
    if i*reg['cost']+j*temp['cost']<=base['budget'])
assert capacity==250 and ready.sum()==2202
# 连续超阈值的小时为一段。按时间顺序累加起点标识，跨日也不截断。
high=a>a.quantile(.9)
runs=a[high].groupby((~high).cumsum()[high]).agg(['size','sum','max'])
export(runs.groupby('size').agg(段数=('sum','size'),单量=('sum','sum')),'episodes')
def picture(name,title):
    data=base64.b64encode((OUT/(name+'.png')).read_bytes()).decode()
    return f'<figure><img alt="{title}" src="data:image/png;base64,{data}"><figcaption>{title}</figcaption></figure>'
def table(frame):
    return '<div>'+frame.to_html(border=0,float_format=lambda x:f'{x:,.2f}')+'</div>'
# 下列解读针对第一阶段固定数据快照，改变样本或配置后需要重新核对文字。
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>订单需求的时间结构与排班粒度选择</title>
<style>
body{{margin:auto;max-width:980px;padding:4vw;color:#19334b;font:16px/1.85 'Microsoft YaHei',sans-serif}}
header{{background:#12344b;color:white;padding:4%;border-radius:12px}}h1{{font-size:clamp(24px,4vw,36px);line-height:1.4}}
h2{{border-top:2px solid #087d79;margin-top:2em;padding-top:16px;font-size:23px}}
strong,figcaption{{color:#00736f}}aside{{padding:18px;background:#eaf6f5;border-left:5px solid #008581;margin:20px 0}}
figure{{margin:24px 0;break-inside:avoid}}img,table{{width:100%}}figcaption,small{{font-size:14px}}
div{{overflow:auto}}table{{border-collapse:collapse;white-space:nowrap;font-size:14px}}th,td{{padding:7px;text-align:right;border-bottom:1px solid #dae6eb}}th{{background:#eef5f8}}
li{{margin:10px 0}}@media print{{body{{font-size:11pt}}h2{{break-after:avoid}}header{{color:black}}table{{font-size:9pt}}}}
</style><header>OLIST　 /　供应链智能决策助手　 /　阶段 2.1
<h1>订单需求的时间结构与排班粒度选择</h1>训练期 2017.02.01 — 2018.03.31　 ·　424 天　 ·　65,509 笔订单</header>
<aside><strong>建议保留两条预测路线，统一还原到小时评估。</strong> 4 小时汇总能减少零值，但会掩盖早间爬坡。即使已知每块的实际总量，按历史比例分配仍有 26.58% 的小时 WAPE。后续应同时看总量误差、峰时缺口和模拟积压。</aside>
<p>数据来自 <a href="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce">Olist 公开订单</a>（CC BY-NC-SA 4.0）。按原始下单时间计数，保留最终取消订单，不换算时区。这里观察的是平台订单到达，不能直接代表单仓工作量。只分析训练段，验证和测试段留作回测。两表时间连续，窗口左闭右开，从零点对齐，逐块求和全部吻合。零值表示没有记录到订单，无法据此排除漏记。</p>
<h2>01　需求水平在变，近期历史更值得检验</h2>
{picture('01_trend','图 1　每日订单与过去 28 天均值。平滑线含当日，仅用于回顾。')}
<p>2017 年 2 月日均 63.6 单，到 2018 年 3 月为 232.6 单。期间并非持续上升，2017 年 11 月日均 251.5 单，12 月回落到 183.0 单。11 月 24 日达到 1,176 单，当日 22 时单小时达到 87 单。只有一个完整的 11 月，无法据此估计每年活动的固定增幅。建议保留极端日，并单独报告其误差。</p>
<h2>02　聚合减少零值，仍保留长尾</h2>
{table(summary[['窗口数','均值','标准差','变异系数','零值数','零值率%','P50','P95','P99','最大值']])}
{picture('02_distribution','图 2　经验累积分布。虚线为第 95 百分位，纵轴表示不超过横轴单量的窗口比例。')}
<p>4 小时聚合后，零值率下降 14.36 个百分点，相对波动也有所下降，但可用窗口数减少四分之三。两种粒度的方差分别达到均值的 6.43 和 20.47 倍，混合不同时段和增长阶段也会抬高这一比值。后续可对比计数损失与绝对误差损失，避免逐窗 MAPE 在零值处失效。</p>
<p>以小时 P90 为界，严格超过 15 单的 845 个小时承载了 26.84% 的订单。共有 {len(runs)} 段连续高峰，最长 {runs['size'].max()} 小时，其中持续至少 3 小时的有 {(runs['size']>=3).sum()} 段。建议分别检查孤立尖峰和持续高峰，后一类更容易累积未处理任务。</p>
<h2>03　星期与时段需要一起看</h2>
{picture('03_weekday','图 3　按星期和窗口起点分组的均值。上下图独立配色，跨图比较请看数值。')}
<p>周一至周五日均 165.73 单，周末 126.38 单，低约 23.7%。周一 08–12 时平均 35.55 单，周日同期约 19.6 单，到了周日晚间需求回升。单独加周末标记容易忽略日内差异。</p>
{picture('04_peaks','图 4　各时段均值、中位数与高位需求。4 小时横坐标 12 代表 12–16 时。')}
<p>04 时平均仅 0.31 单，14 时达到 10.34 单。04–08 时平均 3.19 单，12–16 时平均 39.95 单、P95 达 77 单。08–12 时均值只有 31.44 单，但 P95 达 64.85 单。早间需要关注需求如何爬升，午后则要关注高负荷持续多久。</p>
<h2>04　日、周周期能提供多少信息</h2>
{picture('05_acf','图 5　原序列与周差分的滞后相关。按相同实际时长比较，周差分为本期减上周同期。')}
<p>滞后 24、168、336 小时，小时序列相关系数依次为 0.691、0.635、0.583，4 小时序列为 0.801、0.737、0.680。聚合平滑了短时扰动，相关性更高不能证明预测更准。周差分后，24 小时相关降到 0.222 和 0.345。相隔一周的差分共享一个符号相反的观测值，不应把负相关理解为下周需求会反转。</p>
<h2>05　已知 4 小时总量，能否还原小时需求</h2>
{picture('06_shape','图 6　左图为各时段平均峰值缺口，右图展示偏差最大的单块。')}
<p>非空块内，最大一小时占块总量的比例中位数为 39.29%，均分只给 25%。08–12 时的平均峰值缺口最大，达 4.34 单。2017 年 11 月 17 日 16–20 时记录为 0、0、0、63，均分后最后一小时少了 47.25 单。建议回看原始时间戳，无法确定是集中下单还是记录延迟，暂不填补或删除。</p>
<p>全训练期均分的小时 WAPE 为 30.81%。为公平比较，以下两种拆分共用预热后的 367 天、2,202 块。每块都提供真实总量。历史权重取前 8 周相同星期、相同块中各小时的累计单量，各加 1 后除以块累计量加 4，保证四项和为 1。只用过去数据估计比例。</p>
{table(cmp.iloc[:6])}
<small>MAE 为每小时绝对误差均值（单）。WAPE 为绝对误差之和除以实际总量。峰时欠预测率为实际超过 15 单的小时中正缺口之和除以这些小时的实际单量。后两列单位均为 %。剔除只改变评分样本，历史权重不重算。最高周指 11 月 24 日所在的周一至周日。</small>
{picture('07_compare','图 7　按起始时段比较小时还原误差。凌晨单量小，百分比应与绝对误差一起解读。')}
<p>历史比例使整体 WAPE 降低 3.65 个百分点，剔除峰值周后优势仍在。08–12 时从 35.65% 降至 27.07%，但 12–16 时由 21.64% 升至 22.87%，16–20 时也从 24.17% 升至 25.09%。04–08 时历史比例 WAPE 高达 64.09%，对应 MAE 仅 0.55 单。建议优先检验早间分配，比较历史比例与均匀比例的加权组合。</p>
<aside><strong>实验边界</strong>　以上只衡量块内形状误差。预测时必须使用预测总量，真实块总量不能输入模型。两类误差可能抵消，因此这里的 WAPE 也不能当作预测误差下限。</aside>
<h2>06　从真实订单到模拟排班</h2>
<p>仅作情景压力检查。按一单一任务、每有效人时 5 单、预算 640、正式及临时人次上限 6 和 4 枚举。6 个正式班加 2 个临时班花费 608，理论上限为 (6 × 7 + 2 × 4) × 5 = {capacity} 单。训练期 {(daily>capacity).sum()} 天超过该值，逐日超出部分合计 {daily.sub(capacity).clip(lower=0).sum():,} 单。未考虑到达顺序、空闲和跨日结转，无法据此推断真实积压或 4 小时完成率。</p>
<h2>07　下一阶段的特征实验顺序</h2>
<aside><strong>统一截点</strong>　D 日 16 时一次预测次日全部窗口。仅使用结束时间不晚于截点的历史箱。最新可见小时为 15–16 时，最新可见整块为 12–16 时。目标日 16 时及之后的前一日同期尚不可见。</aside>
<ol>
<li><b>先建立基线。</b> 对比上周同期、过去 4 周同星期同时段均值。加入目标小时或块号、星期、周末与时段交互。小时周期可用正余弦编码，检验午夜衔接。</li>
<li><b>再加入有时间约束的历史量。</b> 48、168、336 小时分别对应小时表 48、168、336 行和块表 12、42、84 行。24 小时滞后只在可见时使用，另设可用标记，缺失可回退到上周同期。严禁用真实零订单替代未知值。</li>
<li><b>跟踪近期水平和波动。</b> 以截点为右界，算过去 7、28 天的每小时均量、标准差、零值比例和短长均值差。同星期同时段再算 4、8 周中位数与极差。预热段只提供历史。活动标签须能证明提前已知，禁用目标日总量、缺口标记和最终订单状态。</li>
<li><b>逐组验证增益。</b> 按时间滚动拟合，训练标签必须在拟合时已完整可见。对比小时直预测、4 小时预测后均分及历史比例拆分。统一在相同日期按小时计算 MAE、WAPE、峰时欠预测率，再将小时预测加总检查块总量。单列早高峰、周末和尖峰日。验证集选方案，测试集最后一次评估。</li>
<li><b>接入排班时再检验业务价值。</b> 在相同预算下以预测量排班，用实际到达回放，比较模拟费用、积压单小时及 4 小时完成率。若整体误差下降但高峰缺口上升，保留双方案供权衡。</li>
</ol><small>复现入口　python -m src.eda　｜　统计表、图表及报告位于 reports/eda。当前阶段未训练预测模型或运行排班求解。</small></html>"""
(OUT/'report.html').write_text(html,encoding='utf-8')
