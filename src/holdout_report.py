"""阶段 2.6 中文报告与排班数据字典。预测已冻结，只读取评分与预测文件。"""
import base64
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from src.holdout_scores import *
def data(key):
    return pd.read_csv(OUT/(key+'.csv'))
s,q,d,paired=[data(key) for key in ['scores','quantiles','daily','paired']]
f=load(FEED/'demand_hourly.csv')
y=load(OUT/'actual_1h.csv').actual
full=s[s.period=='全期']

mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#ccd6dc','axes.titleweight':'bold','axes.titlepad':12,
    'text.color':'#183652','axes.labelcolor':'#183652','axes.titlecolor':'#183652'})
blue,teal,orange,sky,gray='#244e77','#00796e','#c75326','#4382b3','#a9becd'
def panels(height=3.9):
    fig,axes=plt.subplots(1,2,figsize=(12,height),layout='constrained')
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e1ebef')
    return fig,axes

def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=155,bbox_inches='tight')
    plt.close(fig)



routes=['direct_1h','direct_4h','allocated']
titles=['小时直预测','4 小时直预测','4 小时拆回小时']
keys=C['staffing_scenarios']
short=['主方案','小时 M6','小时 Q50','R70','R80','R90']
# 所有评分均在独立文件中输出，绝不把真实值混入需求输入表。
rows=[]
for k in keys:
    z=f[k]
    e=z-y
    rows.append(dict(字段=k,**metrics(y,z,15),峰时欠估单量=(-e[y>15]).clip(lower=0).sum(),
                     累计超估=e.clip(lower=0).sum(),覆盖率=100*(e>=0).mean()))
scenario=pd.DataFrame(rows)
scenario.to_csv(OUT/'scenarios.csv',index=False,encoding='utf-8-sig')
dictionary=pd.DataFrame({'字段':f.reset_index().columns,'定义':[
    '目标小时起点，主键，含起点','窗口结束时刻，不含终点','前一日 16 时的决策截点，每次只取该截点 24 行',
    '按零点对齐的四小时块起点','M6 预测的四小时总量，重复四行，仅供核对，禁止逐行累加',
    '该小时占块内的平滑历史比例，四项和为 1','默认任务期望数，block_M6 × weight',
    '每小时直接预测的均值，常规对照','原始小时中位数，绝对误差对照',
    '排序后小时 70 分位，适度增援情景','排序后小时 80 分位，较高保障情景',
    '排序后小时 90 分位，高需求压力情景','冻结协议版本，单仓模拟，一单对应一个任务']})
dictionary.to_csv(OUT/'field_dictionary.csv',index=False,encoding='utf-8-sig')

fig,axes=panels()
for ax,route,title in zip(axes,routes,titles):
    a=full[full.route==route]
    bars=ax.bar(a.model,a.WAPE,color=[gray,sky,blue,teal,blue,orange],width=.7)
    ax.set(title=title,ylabel='WAPE (%)',ylim=(0,53 if route=='direct_1h' else 40))
    ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
save(fig,'01_native')

fig,axes=panels()
for ax,key,title in zip(axes,['WAPE','峰时欠预测率'],['小时 WAPE (%)','高峰小时欠预测率 (%)']):
    for j,(route,label,col) in enumerate([('direct_1h','小时直预测',blue),('allocated','4 小时拆分',teal)]):
        a=full[full.route==route]
        ax.bar(np.arange(len(a))+(j-.5)*.38,a[key],color=col,width=.37,label=label)
    ax.set(xticks=range(len(a)),xticklabels=a.model,title=title,ylim=(0,55 if key=='WAPE' else 37))
    ax.legend(ncol=2,frameon=False,fontsize=9)
save(fig,'02_common')

fig,axes=plt.subplots(2,1,figsize=(12,5.7),sharex=True,layout='constrained')
# 日总量与逐小时绝对误差的统计口径不同，后者先逐小时取绝对值，再按天累计。
for v,name,col in [(y,'实际量',blue),(f.primary,'主方案',teal),(f.direct_M6,'小时 M6',orange)]:
    total=v.resample('D').sum()
    axes[0].plot(total.index,total,label=name,color=col,lw=1.6)
    if name!='实际量':
        w=(v-y).abs().resample('D').sum().rolling(7).sum()/y.resample('D').sum().rolling(7).sum()
        axes[1].plot(w.index,100*w,label=name,color=col,lw=1.8)
for ax,label in zip(axes,['单 / 日','近 7 天小时 WAPE (%)']):
    ax.set_ylabel(label)
    ax.grid(axis='y',color='#e1ebef')
    ax.legend(ncol=3,frameon=False,loc='upper left',fontsize=9)
    ax.set_ylim(0,ax.get_ylim()[1]*1.17)
    ax.margins(x=.01)
axes[1].xaxis.set_major_formatter(md.DateFormatter('%m-%d'))
save(fig,'03_time')

fig,axes=panels()
for ax,key,title,col in zip(axes,['Bias','峰时欠预测率'],['整体偏差率 (%)','峰时欠预测率 (%)'],[orange,teal]):
    bars=ax.bar(short,scenario[key],color=col,width=.68)
    ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set(title=title,ylim=(-9,56) if key=='Bias' else (0,31))
    ax.axhline(0,color=gray,lw=.9)
    ax.tick_params(axis='x',labelsize=8)
save(fig,'04_risk')

fig,axes=panels()
for ax,route,title in zip(axes,routes,titles):
    ax.plot([45,95],[45,95],color=gray,ls='--',label='理想覆盖')
    part=q[(q.route==route)&(q.period=='全期')].set_index('model')
    for names,col,label in [(Q,blue,'原始 Q'),(R,orange,'重排 R')]:
        ax.plot(C['quantiles'],part.loc[names,'coverage'],color=col,lw=1.6,marker='o',label=label)
    ax.set(title=title,xticks=C['quantiles'],xlabel='目标分位 (%)',ylabel='实际覆盖率 (%)')
    ax.legend(frameon=False,fontsize=9)
save(fig,'05_quantiles')

fig,axes=panels()
for ax,date in zip(axes,['2018-08-02','2018-08-28']):
    z=f.loc[date]
    ax.bar(z.index.hour,y.loc[date],color=gray,label='实际')
    for key,name,col in [('primary','主方案',teal),('direct_M6','小时 M6',blue),('direct_R90','R90',orange)]:
        ax.plot(z.index.hour,z[key],color=col,lw=1.7,label=name)
    ax.set(title=date,ylabel='单 / 小时',xlabel='起始小时',xticks=range(0,24,2))
    ax.set_ylim(0,ax.get_ylim()[1]*1.2)
    ax.legend(ncol=4,frameon=False,fontsize=8)
save(fig,'06_cases')
# 文字解读对应项目固定的 2018 年 6–8 月快照，若更换时间范围应重新核对。
def chart(key, caption):
    data=base64.b64encode((OUT/(key+'.png')).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'

def table(frame):
    return '<div>'+frame.to_html(index=False,border=0,float_format=lambda v:f'{v:.3f}')+'</div>'


def cn(t):
    return t.rename(columns={'model':'模型','route':'评价路线','period':'时期','reference':'对照','delta':'差值','low':'下界','high':'上界','wins':'胜','ties':'平','losses':'负','coverage':'覆盖率','pinball':'分位损失'}).replace(dict(zip(routes,titles)))

cols=['route','model','MAE','RMSE','WAPE','Bias','峰时欠预测率']
monthly=s[(s.period.isin(['六月','七月','八月1–28日']))&(s.route=='allocated')&(s.model=='M6')]
compare=full.pivot(index='model',columns='route',values='WAPE').loc[POINT,routes].rename(columns=dict(zip(routes,titles)))
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>2.6 ｜ 独立测试与排班预测输入</title>
<style>
body{{margin:auto;max-width:1020px;padding:3vw;color:#19334b;font:16px/1.85 "Microsoft YaHei",sans-serif}}
header{{background:#133451;color:white;padding:4%;border-radius:14px}}h1{{font-size:clamp(24px,4vw,36px);line-height:1.4}}
h2{{border-top:2px solid #087d79;margin-top:2em;padding-top:14px;font-size:23px}}strong,figcaption{{color:#00736f}}
aside{{padding:18px;background:#eaf6f5;border-left:5px solid #008581;margin:20px 0}}
figure{{margin:24px 0;break-inside:avoid}}img,table{{width:100%}}figcaption,small{{font-size:14px}}
div{{overflow:auto}}table{{border-collapse:collapse;white-space:nowrap;font-size:14px}}th,td{{padding:7px;text-align:right;border-bottom:1px solid #dae6eb}}th{{background:#eef5f8}}td:first-child,th:first-child{{text-align:left}}
li{{margin:9px 0}}@media print{{body{{font-size:11pt}}h2{{break-after:avoid}}header{{color:black}}table{{font-size:9pt}}tr{{break-inside:avoid}}}}
pre{{background:#edf3f5;padding:15px;overflow:auto}}code{{overflow-wrap:anywhere}}.dict table{{white-space:normal}}.dict td{{text-align:left}}</style>
<header>供应链智能决策助手　 /　 OLIST　 /　 阶段 2.6
<h1>预先选定的排班需求预测，经得起独立测试吗？</h1>
2018.06.01 — 08.28　 ·　89 天　 ·　18,952 笔订单　 ·　2,136 小时　 ·　534 个四小时块</header>
<aside><strong>主输入已固定为 primary，即四小时 M6 预测按历史比例拆回小时。</strong> 测试期 WAPE 为 34.23%，高于直接小时 M6 的 32.26%。但主方案峰时欠预测率为 21.09%，比小时 M6 低 2.41 个百分点。建议将两者作为排班仿真的首对比较对象。已有证据尚不能确定哪个方案的人工成本更低。</aside>
<h2>01　冻结依据与评估边界</h2>
<p>在评分之前写入 configs/holdout_v1.json，协议版本为 {C['version']}。依据 4–5 月验证期，四小时 M6 拆分后的小时 WAPE 为 31.08%，直接预测为 31.86%，总量偏差分别为 +0.92% 和 +2.94%。因此预选拆分方案。验证期删组收益不稳定，保留完整 29 项特征。未用独立测试成绩更换主方案。</p>
<p>协议 SHA-256　<code>{ID}</code></p>
<p>原始数据来自 <a href="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce">Olist</a>，按下单时间统计，包含后来取消的订单。数据无时区信息。平台单量只作为模拟仓库到达量，假设一单一任务。此前检查过全量网格及分区规模，本阶段首次对该测试段的预测进行评分。</p>
<ul><li>每天 16 时一次预测次日全天。2018 年 5 月 31 日首次截断，8 月 27 日最后一次截断。每个模型在截点重新拟合，早前测试日已结束的时间箱可以进入后续训练。冻结的是算法、参数与输入约束，模型权重随可见历史更新。</li>
<li>首日拟合 10,264 条小时标签或 2,566 条四小时标签，末日分别为 12,376 与 3,094 条。所有训练标签必须满足 end ≤ as_of。每行特征也按自身预测截点截取历史。假设已完结时间箱能即时读取，未模拟数据延迟。</li>
<li>M0 取上周同期，M2 取前 8 周同期均值。M5 为随机森林，60 棵树、最大深度 12、每叶至少 8 行、特征比例 0.7。M6 使用原版 LightGBM 平方损失，100 轮、学习率 0.05、15 叶、每叶至少 40 行、L2 正则 2。slim 去掉 6 项同期统计。Q50、Q70、Q80、Q90 独立训练，沿用相同树参数，随机种子 24。</li></ul>
<h2>02　两种粒度的原生测试结果</h2>
{chart('01_native','图 1　比较各自时间窗口内的 WAPE。4 小时误差可能因小时间高估与低估抵消而下降。')}
{table(cn(full[full.route!='allocated'][cols]))}
<p>在冻结的六组点预测候选中，未经排序的 Q50 在两种原生窗口的 WAPE 最低，分别为 31.94% 和 22.66%。但小时 Q50 的峰时欠预测率为 25.61%，四小时 Q50 为 17.13%。slim 的小时误差仅比完整 M6 低约 0.08 个百分点。以上为观察结果，不重新定义主模型。</p>
<small>MAE 与 RMSE 分别为平均绝对误差和均方根误差，单位为单/窗口。WAPE 为绝对误差总和除以实际量，Bias 为净高估量除以实际量。峰时欠预测率为高峰窗口正缺口总量除以这些窗口的实际量。百分比按分组汇总，分母为零留空。峰时门槛提前固定为训练集 P90，超过 15 单/小时或 56 单/四小时，共 410 个小时或 125 个块。</small>
<h2>03　统一到每小时比较</h2>
{chart('02_common','图 2　同一批小时样本，左图比较整体误差，右图只看峰时缺口。')}
{table(compare.reset_index().rename(columns={'model':'模型 · WAPE (%)'}))}
<p>拆分权重为过去 8 周同星期同块内对应小时订单和加 1，再除以块累计总量加 4。四个位置权重和为 1，乘以模型预测块量。拆分 Q50 仅表示中位数块量的分配，不能解释为每小时中位数。主方案相对验证期误差增大约 3.15 个百分点，小时 M6 增大约 0.40 个百分点，两条路线的排序发生反转。</p>
<h3>按天配对的稳定性分析</h3>
{table(cn(paired))}
<p>差值为 primary 减对照的小时 WAPE，单位为百分点。胜负按逐日累计小时绝对误差计算。按连续 7 天循环配对抽样 5,000 次，随机种子 26，列出差值的 2.5% 与 97.5% 分位。主方案比直接 M2 低 2.73 个百分点，但区间包含零。与小时 M6 相比，主方案在 89 天中仅 28 天获胜，差值区间为 +0.48 至 +3.68 个百分点。该诊断未校正多重比较，不能推断长期必然领先。</p>
<h2>04　误差集中在什么时间</h2>
{chart('03_time','图 3　上图按日加总，下图先逐小时取绝对值，再以过去 7 天实际量加权。')}
{table(cn(monthly[['period','窗口数','订单量','预测量','WAPE','Bias','峰时欠预测率']]))}
<p>7 月总量偏差仅 −0.96%，峰时欠预测率却达到 28.77%。主方案在 04–08 时段的 WAPE 达 82.34%，MAE 约 1.02 单。12–16 时段 WAPE 为 33.37%，MAE 约 4.58 单。排班应同时关注缺口发生的时间与绝对规模。</p>
{chart('06_cases','图 4　主方案逐小时绝对误差总和最大的日期与测试末日。两图纵轴不同。')}
<p>8 月 2 日 12 时实际 104 单，主方案预测 16.98 单，R90 仅 21.45 单。8 月 23–28 日累计实际 496 单，主方案预测约 921 单。数据末端可能存在记录不完整或需求变化，无法仅凭订单确定原因。全期保留这些日期。作为事后敏感性检查，去掉最后 6 天，主方案和直接小时 M6 的 WAPE 分别为 32.73% 与 30.72%，排序没有改变。</p>
<h2>05　排班的六种需求输入</h2>
{chart('04_risk','图 5　总量高估与峰时欠估可能同时存在。风险情景用于压力测试。')}
{table(scenario[['字段','预测量','WAPE','Bias','峰时欠预测率','峰时欠估单量','累计超估','覆盖率']])}
<p>高峰小时实际合计 8,203 单。主方案比小时 M6 少低估约 197 单峰时需求，却在所有高估窗口累计多估约 604 单。两者是否值得交换，须在同预算、班次与服务规则下回放。不得把预测差额直接解释为积压、节约或已完成的订单。</p>
{chart('05_quantiles','图 6　原始 Q 和按窗口升序重排后的 R 接近重合。覆盖率为实际单量不超过预测的窗口占比。')}
{table(cn(q[(q.period=='全期')&q.model.isin(R)][['route','model','coverage','pinball','Bias','峰时欠预测率']]))}
<p>原始分位数在 201 个小时和 73 个四小时块存在交叉。R 按同一窗口的四个预测从小到大排序，不用真实量。分位损失为 max(qe, (q−1)e) 的均值，e 为实际减预测。不同 q 的损失权重不同。R80 小时覆盖率 79.82%，这不等于订单按时完成率。R90 是压力情景，无法保证覆盖所有尖峰。</p>
<h2>06　交给排班优化器的数据约定</h2>
<aside>读取 data/staffing/demand_hourly.csv。一个决策日只取一个 as_of 的 24 行，只选一个需求列。默认 primary。六个候选列互斥，不相加。训练标签、测试真值和事后误差不在此表。</aside>
<section class="dict">{table(dictionary)}</section>
<pre>import pandas as pd
df = pd.read_csv("data/staffing/demand_hourly.csv",
                 parse_dates=["start", "as_of"])
t = pd.Timestamp("2018-05-31 16:00")
day = df.loc[df.as_of.eq(t)].sort_values("start")
assert len(day) == 24 and day.start.is_unique
demand = day.primary.to_numpy()  # 仅传入该日的需求向量</pre>
<p>首日 00–04 时预测 6.4045 单，首小时权重 0.57317，得到 3.6709 个期望任务。保留小数，后续若求解器要求整数，需统一缩放或按块守恒取整。先锁定班表，随后才用 reports/holdout/actual_1h.csv 在独立模拟器按 start 回放。若今后按本段回放反复优化策略，需要新的时间段作独立策略评估。</p>
<h2>07　复核与限制</h2>
<p>已复算历史前缀特征，核对 178 个训练截点、逐块分配守恒和六情景输入。首日、7 月 1 日、末日将未知标签增加 100,000，置零不属于当前预测的未来输入，重训两种粒度后预测保持一致。评分从冻结预测读取，forecast.sha256 保存输入摘要。该回测检验固定逐日流程，未运行实际排班或测算人工成本。报告文字对应本次固定样本。</p></html>"""
(OUT/'report.html').write_text(html.replace('单；12','单。12'),encoding='utf8')

