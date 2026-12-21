"""生成 2.5 离线图文报告。先运行 src.optimize、src.opt_reference 和 src.opt_scores。"""
import base64
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from src.opt_scores import *
def data(k):
    return pd.read_csv(OUT/(k+'.csv'))
s,ab,q,c,g,loc=[data(k) for k in ['scores','paired','quantiles','crossing','global','cases']]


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


abl=data('ablation')
imp=data('importance')
labels=['日历周期','历史滞后','同期统计','近期水平与波动']
def pair(title,ylabel='',height=3.8):
    fig,axes=panels(height)
    for ax,h in zip(axes,[1,4]):
        ax.set(title=f'{h} 小时 · {title}',ylabel=ylabel)
    return fig,axes

fig,axes=pair('训练期 Optuna 搜索','内部 WAPE (%)')
for h,ax in zip([1,4],axes):
    t=frames(h)[2]
    ax.scatter(t.number,t.value,c=sky,s=24,label='每次试验')
    ax.step(t.number,t.value.cummin(),where='post',c=teal,lw=2,label='截至该次最低')
    k=t.value.idxmin()
    ax.scatter(k,t.value.min(),s=52,c=orange,zorder=5)
    ax.set_xlabel('试验编号（0 为原版 M6）')
    ax.legend(frameon=False,fontsize=9)
save(fig,'01_search')

fig,axes=pair('分期预测误差','WAPE (%)')
for h,ax in zip([1,4],axes):
    periods=['4月','5月','全部','前52天','末9天']
    for j,(model,label,col) in enumerate([('M6','原版 M6',blue),('opt','调参版',teal)]):
        vals=s[(s.h==h)&(s.model==model)].set_index('period').loc[periods,'WAPE']
        bars=ax.bar(np.arange(5)+(j-.5)*.4,vals,color=col,width=.38,label=label)
        ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
    ax.set(xticks=range(5),xticklabels=periods,ylim=(0,65 if h==1 else 40))
    ax.legend(frameon=False,ncol=2,fontsize=9,loc='upper left')
save(fig,'02_time')

fig,axes=pair('删除特征后的误差变化','WAPE 差（百分点）',4.2)
for ax,h in zip(axes,[1,4]):
    for j,(m,col,label) in enumerate([('M6',blue,'原版 M6'),('opt',teal,'调参版')]):
        a=abl[(abl.h==h)&(abl.model==m)]
        ax.errorbar(np.arange(4)+(j-.5)*.21,a.delta,yerr=[a.delta-a.low,a.high-a.delta],
                    color=col,fmt='o',capsize=4,label=label)
    ax.axhline(0,c=orange,ls='--')
    ax.set(xticks=range(4),xticklabels=labels,ylim=(-9.5,10.5))
    ax.legend(frameon=False,fontsize=9,ncol=2,loc='upper left')
save(fig,'03_ablations')

fig,axes=pair('平均绝对 SHAP 值','',4.6)
for ax,h in zip(axes,[1,4]):
    v=imp[imp.h==h].pivot(index='feature',columns='model',values='mean_abs').nlargest(8,'M6').iloc[::-1]
    ax.grid(False)
    for j,(m,col,label) in enumerate([('M6',blue,'原版 M6'),('opt',teal,'调参版')]):
        ax.barh(np.arange(len(v))+(j-.5)*.38,v[m],height=.35,color=col,label=label)
    ax.set(yticks=range(8),yticklabels=v.index,xlabel='单 / 窗口')
    ax.legend(frameon=False,fontsize=9,loc='lower right')
save(fig,'04_shap')

fig,axes=pair('5 月 17 日 16 时起 · 原版 M6','',4.4)
for ax,h in zip(axes,[1,4]):
    row=data(f'ref_shap_{h}h').set_index('start').loc['2018-05-17 16:00:00']
    v=row.drop(['base','raw'])
    top=v.loc[v.abs().nlargest(5).index].copy()
    top['其余 24 项']=v.sum()-top.sum()
    top=top.iloc[::-1]
    bars=ax.barh(top.index,top,color=[teal if n>0 else orange for n in top])
    ax.grid(False)
    ax.bar_label(bars,fmt='%+.2f',padding=3,fontsize=9)
    ax.margins(x=.23)
    ax.axvline(0,c=blue,lw=.7)
    ax.set_xlabel(f"基准 {row.base:.2f} 单   →   预测 {row.raw:.2f} 单")
save(fig,'05_case')

fig,axes=pair('分位数校准','实际覆盖率 (%)')
for ax,h in zip(axes,[1,4]):
    ax.plot([45,100],[45,100],ls='--',color=gray,label='理想覆盖')
    for period,col in [('全部',teal),('末9天',orange)]:
        v=q[(q.h==h)&(q.period==period)&q.model.str.startswith('Q')]
        ax.plot(QUANT,v.coverage,marker='o',color=col,label=period)
    ax.set(xticks=QUANT,ylim=(43,104),xlabel='目标分位 (%)')
    ax.legend(frameon=False,fontsize=9,loc='lower right')
save(fig,'06_calibration')

fig,axes=pair('累计预测缺口与富余','单')
for ax,h in zip(axes,[1,4]):
    v=q[(q.h==h)&(q.period=='全部')&q.model.str.startswith('Q')]
    for j,(key,col,label) in enumerate([('short',teal,'欠估量'),('excess',orange,'超估量')]):
        bars=ax.bar(np.arange(4)+(j-.5)*.38,v[key],color=col,width=.37,label=label)
        ax.bar_label(bars,fmt='%.0f',padding=3,fontsize=9)
    ax.set(xticks=range(4),xticklabels=v.model,ylim=(0,v.excess.max()*1.2))
    ax.legend(frameon=False,ncol=2,fontsize=9,loc='upper left')
save(fig,'07_risk')

fig,axes=pair('5 月 17 日 · 修正后分位数','单 / 窗口')
for h,ax in zip([1,4],axes):
    f=frames(h)[0].loc['2018-05-17']
    x=f.index.hour
    ax.fill_between(x,f.R50,f.R90,alpha=.2,color=teal,label='R50 至 R90')
    ax.plot(x,f.R80,color=teal,marker='.',label='R80')
    ax.plot(x,f.actual,color=blue,marker='o',ms=4,label='实际量')
    ax.set(xticks=x[::2] if h==1 else x,xlabel='窗口起始小时',ylim=(0,1.32*f.actual.max()))
    ax.legend(ncol=3,loc='upper left',fontsize=9,frameon=False)
save(fig,'08_fan')
# 文字解读对应项目固定的 2018 年 4–5 月快照，若更换时间范围应重新核对。
def chart(key, caption):
    data=base64.b64encode((OUT/(key+'.png')).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'

def table(frame):
    return '<div>'+frame.to_html(index=False,border=0,float_format=lambda v:f'{v:.3f}')+'</div>'


def names(frame):
    return frame.rename(columns={'h':'小时','model':'方案','group':'移除组','delta':'差值','low':'下界','high':'上界',
        'coverage':'覆盖率','short':'欠估量','excess':'超估量','type':'版本','n':'窗口数','crossed':'交叉数','rate':'交叉率',
        'interval50_90':'区间覆盖率','width':'平均宽度'}).replace(
        {'calendar':labels[0],'lags':labels[1],'season':labels[2],'recent':labels[3],'opt':'调参版'})
point=pd.concat([s[s.model.isin(['M6','opt','M5'])],q[q.model=='Q50']])
comparison=point[point.period=='全部'].sort_values(['h','model'])[['h','model','MAE','RMSE','WAPE','Bias','峰时欠预测率']]
quant=q[(q.period=='全部')&q.model.str.startswith('Q')][['h','model','coverage','pinball','WAPE','Bias','峰时欠预测率','short','excess']]
trialstats=[]
for h in [1,4]:
    t=frames(h)[2]
    for k in [0,t.value.idxmin()]:
        trialstats.append([h,k,*t.loc[k,[f'user_attrs_fold{i}' for i in range(1,6)]],t.loc[k,'value']])
tr=pd.DataFrame(trialstats,columns='小时 编号 11月 12月 1月 2月 3月 合并WAPE'.split())
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>2.5 ｜ 需求预测的优化、解释与风险</title>
<style>
body{{margin:auto;max-width:1020px;padding:3vw;color:#19334b;font:16px/1.85 "Microsoft YaHei",sans-serif}}
header{{background:#133451;color:white;padding:4%;border-radius:14px}}h1{{font-size:clamp(24px,4vw,36px);line-height:1.4}}
h2{{border-top:2px solid #087d79;margin-top:2em;padding-top:14px;font-size:23px}}strong,figcaption{{color:#00736f}}
aside{{padding:18px;background:#eaf6f5;border-left:5px solid #008581;margin:20px 0}}
figure{{margin:24px 0;break-inside:avoid}}img,table{{width:100%}}figcaption,small{{font-size:14px}}
div{{overflow:auto}}table{{border-collapse:collapse;white-space:nowrap;font-size:14px}}th,td{{padding:7px;text-align:right;border-bottom:1px solid #dae6eb}}th{{background:#eef5f8}}td:first-child,th:first-child{{text-align:left}}
li{{margin:9px 0}}@media print{{body{{font-size:11pt}}h2{{break-after:avoid}}header{{color:black}}table{{font-size:9pt}}tr{{break-inside:avoid}}}}
</style>
<header>OLIST　 /　供应链智能决策助手　 /　阶段 2.5
<h1>LightGBM 调参后，哪些预测值得保留？</h1>
2018 年 4 月 1 日至 5 月 31 日　 ·　61 个验证日　 ·　13,812 笔订单　 ·　两种时间粒度</header>
<aside><strong>建议保留原版 M6，增加小时 Q50 作为对照。</strong> Optuna 选出的两套参数在训练期内部排名第一，但都没有降低 4–5 月的全期 WAPE。小时 Q50 把 WAPE 降至 30.88%，同时扩大了高峰缺口。排班研究应同时比较常规需求、偏保守的情景与实际用工成本。</aside>
<h2>01　对照设置与时间边界</h2>
<p>沿用 <a href="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce">Olist 公开数据</a>，按下单时间计数，保留最终取消订单。平台到达量是需求信号，不能直接解释为单仓任务。窗口从零点对齐，含起点不含终点，假设每箱结束时即可取数。每个目标日的 24 或 6 行特征均以其前一天 16 时为信息上界。</p>
<ol><li><b>内部搜索。</b> 数据始于 2017 年 2 月 1 日，首个预热完成的训练目标日为 3 月 30 日。只用训练段，最晚标签结束时刻为 2018 年 3 月 31 日 16 时。五折起点依次为 2017 年 11、12 月及 2018 年 1、2、3 月的 15 日。每折用起点前一天 16 时已结束的所有训练标签拟合，模型固定 14 天，逐日更新各自截点可见的特征。</li>
<li><b>逐日验证。</b> 先冻结参数，再以扩展窗口逐日重训。首日可训练 8,800 个小时或 2,200 个四小时块，末日分别为 10,240 和 2,560。只允许已结束的验证期窗口进入后续训练。评价覆盖 1,464 个小时和 366 个四小时块。内部固定两周与外部每日重训存在频率差异，需要在解释参数迁移时考虑。</li>
<li><b>使用范围。</b> 4–5 月已在之前阶段用于模型比较，以下结果属于验证期研究。6 月 1 日开始的测试数据未参与调参、特征选择、SHAP 或评分。本阶段没有重估人效或运行排班。</li></ol>
<h2>02　Optuna 搜索与验证表现</h2>
<p>用 TPE 采样，随机种子 25，每个粒度独立搜索 30 组，包括第 0 组原版 M6，共 300 次内部拟合。所有候选使用平方损失，负值截为零，目标为五折绝对误差总和除以五折实际订单总量。未按外部验证结果重新搜索。M5 是上阶段随机森林，M6 为原版 LightGBM 均值回归。</p>
<table><tr><th>参数</th><th>搜索范围</th><th>原版 M6</th><th>小时 #12</th><th>4 小时 #25</th></tr>
<tr><td>叶节点上限</td><td>7–31</td><td>15</td><td>18</td><td>14</td></tr>
<tr><td>提升轮数</td><td>60–180，步长 20</td><td>100</td><td>180</td><td>80</td></tr>
<tr><td>学习率</td><td>0.02–0.10，对数</td><td>0.05</td><td>0.04562</td><td>0.09362</td></tr>
<tr><td>每叶最少样本</td><td>20–120，步长 10</td><td>40</td><td>90</td><td>20</td></tr>
<tr><td>L2 正则</td><td>0.1–10，对数</td><td>2</td><td>0.10388</td><td>0.24031</td></tr>
<tr><td>列采样率</td><td>0.65–1.00</td><td>1</td><td>0.97986</td><td>0.99549</td></tr></table>
{chart('01_search','图 1　点为每次内部评分，阶梯线为运行至当次的最低 WAPE。橙点为选中参数。')}
{table(tr)}
<p>小时内部 WAPE 从 39.75% 降至 38.06%，其中 12 月这一折从 61.97% 降至 44.40%，但另有三折变差。4 小时从 33.54% 降至 30.66%。大幅改善集中在部分时期，内部最低分不能保证未来月份也受益。</p>
<h3>外部验证期的同粒度比较</h3>
{table(names(comparison))}
<small>MAE、RMSE 为单/窗口。WAPE、Bias 和峰时欠预测率为百分数。Q50 是单独训练的中位数模型。</small>
{chart('02_time','图 2　按月及前 52 天、末 9 天拆解。每个区间重新合计，不平均每日百分比。')}
<p>调参版的全期 WAPE 分别比原版高 3.44 和 0.22 个百分点。5 月 23–31 日的需求回落期间，小时误差从 54.63% 降至 48.69%，4 小时从 32.54% 降至 30.26%，但不足以抵消前 52 天的损失。调参版小时净高估 8.99%，低估高峰的程度也有所下降。暂不替换原版。</p>
<h2>03　移除哪组输入会影响预测</h2>
<p>每次只删一组后从头训练，其余字段及参数不变，分别在原版和调参版上重复。日历周期 9 项包括时段、星期、月份与周期编码。历史滞后 5 项包含昨日可见标记及回退值。同期统计 6 项为 4 周和 8 周同一时段的均值、中位数与极差。近期水平与波动 9 项包括 7 天及 28 天滚动统计和趋势差。</p>
{chart('03_ablations','图 3　点为删组 WAPE 减完整模型 WAPE，正值表示删组后变差。误差线是 7 天循环分块配对重抽样区间。')}
{table(names(abl))}
<small>WAPE 列为删组后的百分数。差值和区间单位为百分点。共同抽取 5,000 组日期，每次拼接连续 7 天的块至 61 天。上下界为差值的 2.5% 与 97.5% 分位数，未做多重比较校正，仅用于稳定性诊断。</small>
<p><strong>日历周期最值得稳定保留。</strong> 两种粒度、两套参数删去日历后误差均上升，四个区间均在零以上。4 小时删除近期统计后，原版与调参版误差各增加 2.18 和 3.02 个百分点，但区间跨零。小时级该组的影响随参数翻转。</p>
<p>原版删去同期统计后，小时 WAPE 从 31.86% 降至 31.25%，4 小时从 20.24% 降至 19.87%。两个区间都包含零，不能据此确定应永久删除。单组消融还允许其他字段替代被删信息，例如 lag168 与 8 周同期均值共享部分历史。</p>
<h2>04　TreeSHAP 如何解释每个窗口</h2>
<p>调用 LightGBM 原生 pred_contrib，按每一天当时拟合的树计算 TreeSHAP，无需事后汇集验证数据作背景。每行最后的基准值加上 29 项带符号贡献，等于该模型的原始输出。小时调参版有 15 个负输出在评分时截为零，解释仍以截零前为准。</p>
{chart('04_shap','图 4　按原版平均绝对 SHAP 值选前八项，与调参版并列。贡献单位是单/窗口，跨粒度请对照排名。')}
<p>小时原版最依赖 same_8w_mean，平均绝对贡献 2.51 单。4 小时原版最依赖 same_8w_median，平均绝对贡献 9.49 单。SHAP 解释现有树如何分配预测值。消融则允许模型重训和改用其他信息。这解释了为什么同期特征在 SHAP 中靠前，移除后仍可能维持精度。</p>
{chart('05_case','图 5　同一开始时刻的两个预测。前五项按贡献绝对值选取，其余项按符号合计。')}
<p>5 月 17 日 16–17 时，原版小时模型从 7.33 单的基准值出发，8 周均值贡献约 +3.50，近期波动贡献 +2.51，全部相加预测 20.19 单，实际 72 单。同期 16–20 时模型基准 29.30 单，预测 71.30 单，实际 108 单。SHAP 能解释已预测的上调，无法判定突发订单的现实原因。</p>
<h2>05　多分位数能否兼顾缺口与闲置</h2>
<p>沿用 M8 的树参数，每个分位数独立训练，只改变分位损失。令 e 为实际减预测，Pinball 为 max(qe, (q−1)e) 的样本均值。Q70 对低估与高估的损失权重为 7∶3，Q80 为 4∶1，Q90 为 9∶1。权重未用企业成本标定。不同 q 的损失函数不同，不据此跨分位排序。</p>
{table(names(quant))}
<small>表中 Q 为原始预测。覆盖率为实际不高于预测的窗口百分比。欠估量与超估量分别累计正缺口和富余，单位为单，不代表真实缺工或闲置成本。</small>
{chart('06_calibration','图 6　灰线表示名义覆盖率。计数为离散值，出现并列时实际覆盖率可能高于名义值。')}
<p>小时 Q50 的 WAPE 比原版低 0.98 个百分点，但峰时欠预测率从 21.07% 提高到 25.20%。4 小时 Q90 覆盖率只有 85.79%，最后 9 天却达到 100%。高分位也会随需求水平变化而失准，覆盖率不能解释为订单履约率。</p>
{chart('07_risk','图 7　提升分位数会压低缺口，同时增加超估。两图纵轴独立。')}
<p>小时 Q70 的峰时欠预测率约 13.91%，净高估约 17.89%。提高至 Q80 后分别为 9.66% 和 31.47%。建议先用 Q70 与 Q80 对照临时人力需求，再将 Q90 作为高负荷压力情景。预算、班次和积压回放完成前，无法断定经济最优分位数。</p>
<h3>分位数交叉检查</h3>
{table(names(c[c.period=='全部'].drop(columns='period')))}
<p>若相邻高分位低于低分位超过 1e−10，该窗口记为一次交叉。逐行将四个预测从小到大排序得到 R50 至 R90，不读真实量。小时有 105 个、4 小时有 51 个原始交叉窗口，修正后均为零。排序只保证顺序，不能保证校准。区间覆盖率指实际落在 50 至 90 分位之间的比例，名义跨度为 40 个百分点。</p>
{chart('08_fan','图 8　排序后的中位至高分位区间。5 月 17 日 16 时，小时 R90 约 24.63 单，四小时 R90 约 82.36 单，均未覆盖实际尖峰。')}
<h2>06　审计、交付与下一步</h2>
<ul><li>对两个粒度全部 428 个目标日截断原始历史，重算输入。检查内部五折在修改外部数据后完全不变。核查 122 个滚动截点、3,660 行 SHAP 加和、原版 M6 与 Q80 复现及分位排序。</li>
<li>在 4 月 1 日、5 月 1 日和 5 月 31 日把截点后未知标签加 100,000，置零无关未来输入，同时保留已验证的目标日特征。重新训练两套回归、删组及分位模型，逐窗预测与贡献保持一致。</li>
<li>WAPE 为绝对误差总和除以实际总量，Bias 为预测总量减实际总量后除以实际总量。峰时为实际超过训练段 P90 的窗口，阈值分别为 15 与 56 单。峰时欠预测率为峰时正缺口总和除以峰时订单量。</li>
<li>下一阶段先固定比较对象。保留原版 M6，小时 Q50 作绝对误差对照，R70、R80 作风险情景。按同一小时尺度和同一预算回放。测试集只在方案冻结后打开，不根据测试成绩再调参。</li></ul>
<small>详见压缩包 README。文字解读对应固定 2018 年 4–5 月快照，替换数据后应重新核对。</small></html>"""
(OUT/'report.html').write_text(html,encoding='utf8')
