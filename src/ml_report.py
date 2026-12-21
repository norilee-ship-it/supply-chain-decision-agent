"""生成 2.4 离线图文报告。先运行 src.ml 和 src.ml_scores。"""
import base64
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from src.ml_scores import OUT, ALL, pd, np, read_predictions

mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#ccd6dc','axes.titleweight':'bold','axes.titlepad':12,
    'text.color':'#183652','axes.labelcolor':'#183652','axes.titlecolor':'#183652'})
blue,teal,orange,sky,gray='#244e77','#00796e','#c75326','#4382b3','#a9becd'
s=pd.read_csv(OUT/'scores.csv')
r=pd.read_csv(OUT/'risk.csv')
d=pd.read_csv(OUT/'daily.csv',parse_dates=['日期'])
g=pd.read_csv(OUT/'gain.csv',index_col=0)
pair=pd.read_csv(OUT/'paired.csv')
direct=['小时直预测','四小时直预测']
split='四小时按历史拆分'
full=s[s.分组=='全期']
risk=r[(r.分组=='全期') & r.路线.isin(direct)]
# 固定用上一阶段已识别的需求回落期作敏感性分析，正式成绩仍用全部 61 天。
z=d[d.日期<'2018-05-23'].groupby(['路线','模型']).sum(numeric_only=True)
early=(100*z.绝对误差/z.实际).unstack().loc[direct+[split],ALL]
early.to_csv(OUT/'first52.csv',encoding='utf-8-sig')

def panels(height=3.9):
    fig,axes=plt.subplots(1,2,figsize=(12,height),layout='constrained')
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e1ebef')
    return fig,axes

def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=155,bbox_inches='tight')
    plt.close(fig)

fig,axes=panels()
for ax,route,ref in zip(axes,direct,['M2','M0']):
    frame=full[full.路线==route].set_index('模型')
    bars=ax.bar(ALL,frame.WAPE,color=[gray]*4+[blue,blue,teal,blue,orange],width=.75)
    ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.axhline(frame.loc[ref,'WAPE'],ls='--',lw=1,color=blue,zorder=0)
    ax.set(title=route,ylabel='WAPE (%)',ylim=(0,49 if ref=='M2' else 32))
save(fig,'01_models')

fig,axes=plt.subplots(2,1,figsize=(12,6),layout='constrained',sharex=True)
for ax,route,ref in zip(axes,direct,['M2','M0']):
    data=d[(d.路线==route)&(d.模型==ref)]
    ax.plot(data.日期,data.实际,color=blue,lw=2,label='实际日总量')
    ax.plot(data.日期,data.预测,color=orange,lw=1.4,ls='--',label=ref+' 基准')
    ax.plot(data.日期,d[(d.路线==route)&(d.模型=='M6')].预测.values,color=teal,lw=1.7,label='M6')
    ax.axvspan(pd.Timestamp('2018-05-23'),pd.Timestamp('2018-06-01'),color=orange,alpha=.1)
    ax.set(title=route+' · 按日加总',ylim=(0,445),ylabel='单 / 日')
    ax.legend(loc='upper left',frameon=False,ncol=3,fontsize=9)
    ax.margins(x=.01)
ax.xaxis.set_major_formatter(md.DateFormatter('%m-%d'))
save(fig,'02_daily')

fig,axes=panels()
for ax,route,ref in zip(axes,direct,['M2','M0']):
    group=d[d.路线==route].pivot(index='日期',columns='模型',values='绝对误差')
    for name,color in zip(['M5','M6','M7'],[sky,teal,orange]):
        ax.plot(group.index,(group[ref]-group[name]).cumsum(),lw=2,label=name,color=color)
    ax.axhline(0,color=blue,lw=.8)
    ax.axvspan(pd.Timestamp('2018-05-23'),pd.Timestamp('2018-06-01'),color=orange,alpha=.09)
    ax.set(title=route+' · 相对 '+ref,ylabel='累计减少的绝对误差（单）')
    ax.xaxis.set_major_formatter(md.DateFormatter('%m-%d'))
    ax.xaxis.set_major_locator(md.DayLocator(interval=12))
    ax.legend(frameon=False,ncol=3,loc='upper left')
save(fig,'03_cumulative')

fig,axes=panels()
for ax,route in zip(axes,direct):
    sub=risk[(risk.路线==route)&risk.模型.isin(['M5','M6','M7','M8'])]
    loc=np.arange(len(sub))
    for off,field,col in [(-.19,'欠估量',teal),(.19,'超估量',orange)]:
        bars=ax.bar(loc+off,sub[field],width=.37,color=col,label=field)
        ax.bar_label(bars,fmt='%.0f',padding=2,fontsize=9)
    ax.set(title=route,xticks=loc,xticklabels=sub.模型,ylabel='累计单量',ylim=(0,sub.超估量.max()*1.23))
    ax.legend(frameon=False,ncol=2,loc='upper left')
save(fig,'04_tradeoff')

fig,axes=panels(4.2)
for ax,h in zip(axes,[1,4]):
    part=g.filter(like=f'{h}h_')*100
    best=part.mean(axis=1).nlargest(7).index
    vals=part.loc[best]
    ax.imshow(vals,aspect='auto',cmap='GnBu',vmin=0,vmax=65)
    ax.grid(False)
    ax.set(yticks=range(7),yticklabels=best,xticks=range(3),xticklabels=['M6','M7','M8'],
           title=f'{h} 小时 · 平均增益占比 (%)')
    for i,j in np.ndindex(vals.shape):
        v=vals.iloc[i,j]
        ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>37 else blue)
save(fig,'05_gain')

fig,axes=panels()
for ax,metric,title in zip(axes,['WAPE','峰时欠预测率'],['小时 WAPE (%)','小时峰时欠预测率 (%)']):
    for j,route,col in [(0,direct[0],blue),(1,split,teal)]:
        f=full[full.路线==route]
        ax.bar(np.arange(9)+(j-.5)*.4,f[metric],width=.38,color=col,label=route)
    ax.set(title=title,xticks=range(9),xticklabels=ALL,ylim=(0,53 if metric=='WAPE' else 31))
    ax.legend(ncol=2,frameon=False,fontsize=9)
save(fig,'06_hourly')

fig,axes=panels()
p=read_predictions(1)
for ax,day,title in zip(axes,['2018-05-17','2018-05-24'],['5 月 17 日 · 突发尖峰','5 月 24 日 · 需求回落']):
    f=p.loc[day]
    ax.bar(f.index.hour,f.actual,color=gray,label='实际量')
    for name,col in zip(['M2','M6','M8'],[blue,teal,orange]):
        ax.plot(f.index.hour,f[name],color=col,label=name,lw=1.7,ls='--' if name=='M2' else '-')
    ax.set(title=title,xticks=range(0,24,2),xlabel='起始小时',ylabel='单 / 小时',ylim=(0,1.23*f[['actual','M2','M6','M8']].max().max()))
    ax.legend(ncol=4,loc='upper left',fontsize=9,frameon=False)
save(fig,'07_days')
# 文字解读对应项目固定的 2018 年 4–5 月快照，若更换时间范围应重新核对。
def chart(key, caption):
    data=base64.b64encode((OUT/(key+'.png')).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'

def table(frame):
    return '<div>'+frame.to_html(index=False,border=0,float_format=lambda v:f'{v:.3f}')+'</div>'

native=full[full.路线.isin(direct)][['路线','模型','MAE','RMSE','WAPE','Bias','峰时欠预测率']]
monthly=s[s.路线.isin(direct)&s.分组.isin(['4月','5月'])].pivot(index='模型',columns=['路线','分组'],values='WAPE')
monthly.columns=[' · '.join(col) for col in monthly.columns]
routes=full[full.粒度==1].pivot(index='模型',columns='路线',values=['WAPE','峰时欠预测率'])
routes.columns=[' · '.join(col) for col in routes.columns]
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>2.4 ｜ Olist 机器学习预测与 LightGBM 回测</title>
<style>
body{{margin:auto;max-width:1020px;padding:3vw;color:#19334b;font:16px/1.85 "Microsoft YaHei",sans-serif}}
header{{background:#133451;color:white;padding:4%;border-radius:14px}}h1{{font-size:clamp(24px,4vw,36px);line-height:1.4}}
h2{{border-top:2px solid #087d79;margin-top:2em;padding-top:14px;font-size:23px}}strong,figcaption{{color:#00736f}}
aside{{padding:18px;background:#eaf6f5;border-left:5px solid #008581;margin:20px 0}}
figure{{margin:24px 0;break-inside:avoid}}img,table{{width:100%}}figcaption,small{{font-size:14px}}
div{{overflow:auto}}table{{border-collapse:collapse;white-space:nowrap;font-size:14px}}th,td{{padding:7px;text-align:right;border-bottom:1px solid #dae6eb}}th{{background:#eef5f8}}td:first-child,th:first-child{{text-align:left}}
li{{margin:9px 0}}@media print{{body{{font-size:11pt}}h2{{break-after:avoid}}header{{color:black}}table{{font-size:9pt}}tr{{break-inside:avoid}}}}
</style>
<header>OLIST　 /　供应链智能决策助手　 /　阶段 2.4
<h1>机器学习在哪些时段改善了订单预测？</h1>
2018 年 4 月 1 日至 5 月 31 日　 ·　61 个预测日　 ·　13,812 笔订单　 ·　610 次模型拟合</header>
<aside><strong>建议用 M6 做常规需求预测，用 M8 构造高需求情景。</strong> M6 在两种原生粒度上取得最低全期 WAPE。小时级相对 8 周均值降低 3.44 个百分点，4 小时级相对上周同期降低 5.29 个百分点。小时级优势主要来自最后 9 天，保留原基线和随机森林作后续对照。</aside>
<h2>01　预测任务与信息边界</h2>
<p>数据来自 <a href="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce">Olist 公开订单</a>。按下单事件计数，保留后来取消的订单，沿用原始时间戳。平台需求用于研究，不代表真实单仓的作业量。窗口从零点对齐，含起点、不含终点，不包含模拟人效、仓库预算或履约状态。</p>
<p>每天 16 时一次性预测次日全部 24 个小时或 6 个四小时块。首个截点为 3 月 31 日 16 时，末次为 5 月 30 日 16 时。累计 1,464 个小时和 366 个四小时块。使用扩展窗口逐日重新拟合，每个截点仅纳入已结束的标签，已结束的验证期窗口可供之后的预测使用。该结果适用于每天重训的场景。</p>
<ul><li>2017 年 2 月 1 日起积累历史，首个可用训练目标日为 3 月 30 日。小时训练行数由 8,800 增至 10,240，四小时由 2,200 增至 2,560。首次预测排除 3 月 31 日 16 时后的所有订单。</li>
<li>沿用阶段 2.2 的 29 个输入字段，涵盖日历、滞后、同期和滚动统计。目标时段在 16 时及之后时，昨日同期回退至上周同期。历史统计只用截至相应决策时刻的订单，假设时间箱结束即可获取。</li>
<li>模型固定设置，不在验证期早停或搜索参数。每折独立拟合预处理。预测完成后才合并实际量打分。6 月 1 日开始的测试期不进入本次训练、回测或比较。</li></ul>
<h2>02　五个模型如何学习需求</h2>
<p>基准 M0 为上周同期，M1、M2 分别为 4 周和 8 周同期均值，M3 为 4 周同期中位数。直接复用阶段 2.3 逐窗预测并复核指标。以下模型分别按粒度独立训练，负预测截为零，保留小数。</p>
<ul><li><b>M4 岭回归。</b> 正则强度 10，LSQR 求解。起始小时、星期、月份和周内时段做独热编码，其余字段标准化。用于判断简单的线性组合能否超过历史平均。</li>
<li><b>M5 随机森林。</b> 60 棵树，最大深度 12，每叶至少 8 条，候选特征比例 0.7。作为另一种非线性方法检查梯度提升的增益。</li>
<li><b>M6 LightGBM 平方损失。</b> 估计条件均值，较大偏差受到更重惩罚，适合比较日常规模与极端误差。</li>
<li><b>M7 LightGBM Poisson。</b> 用计数目标和对数链接保证均值为正，检查零单和低需求场景是否能从该目标中受益。采用计数目标不保证误差更低。</li>
<li><b>M8 LightGBM Q80。</b> 估计条件第 80 百分位。低估一单罚 0.8，高估一单罚 0.2。这个 4 比 1 的权重是本次实验假设，尚未由企业用工或积压成本标定。</li></ul>
<p>三种 LightGBM 共用 100 轮、学习率 0.05、最多 15 叶、每叶至少 40 条、L2 正则 2。树模型随机种子 24。相同容量方便比较目标函数，未针对单个模型寻优。</p>
<h2>03　原生时间粒度的成绩</h2>
{chart('01_models','图 1　虚线为上一阶段各粒度最低 WAPE。灰色为基准，绿色为 M6，橙色为高分位 M8。两图纵轴尺度不同。')}
<h3>小时级 · 每次预测 24 个窗口</h3>
{table(native[native.路线==direct[0]].drop(columns='路线'))}
<p>小时 M6 比 M2 的 WAPE 相对降低约 9.7%，RMSE 从 4.812 降至 4.329 单。M4 只降低约 0.05 个百分点。M5 的峰时欠预测率为 19.07%，优于 M6 的 21.07%，代价是总量高估更明显。</p>
<h3>4 小时级 · 每次预测 6 个窗口</h3>
{table(native[native.路线==direct[1]].drop(columns='路线'))}
<p>4 小时 M6 比 M0 的 WAPE 相对降低约 20.7%。M6 领先 M5 仅 0.14 个百分点，峰时缺口反而略高于 M0。两种粒度中，M7 总量偏差的绝对值最小，但逐窗 WAPE 均高于 M6。正负偏差抵消可使总量接近，不能据此判断排班已准确。</p>
<small>MAE、RMSE 单位为单/窗口。WAPE、Bias 与峰时欠预测率均为百分数。不同粒度的误差不能直接比较。</small>
<h2>04　平均改善是否持续</h2>
{chart('02_daily','图 2　按日加总的预测和实际订单。阴影为上一阶段已观察到的 5 月 23–31 日需求回落期。')}
{table(monthly.reset_index())}
<p>表内为月度 WAPE（%）。5 月小时 M6 比 M2 低 6.02 个百分点，4 月差距只有约 0.87 个百分点。最后 9 天实际 1,114 单，小时 M2 预测约 2,208 单、小时 M6 约 1,437 单、4 小时 M6 约 1,293 单。M6 减轻了高估，仍未完全跟上变化。仅凭订单表不能确定记录下降的原因。</p>
{chart('03_cumulative','图 3　逐日累加“基准绝对误差 − 模型绝对误差”。正值表示截至当日累计误差低于基准，向下表示当天比基准差。')}
<h3>只看前 52 天的敏感性检查 · WAPE（%）</h3>
{table(early.reset_index())}
<p>截止 5 月 22 日，小时 M6 为 29.87%，略高于 M2 的 29.53%。4 小时 M6 为 19.16%，与 M2 的 19.15% 接近，M5 为 18.43%。因此全期排名受回落期影响较大。该检查只改变评分区间，没有删除训练日或重选模型参数。</p>
<h3>按天配对的稳定性检查</h3>
{table(pair[pair.模型.isin(['M5','M6','M7'])])}
<p>差值为模型减基准的 WAPE，负值更好，单位为百分点。按当日逐窗绝对误差总和计胜平负。以连续 7 天为一块循环配对重抽 5,000 次，每次拼成 61 天，取差值的 2.5% 和 97.5% 分位数。小时 M6 有 37 天胜出，区间跨零。4 小时 M6 有 41 天胜出，区间在零以下。仅用于观察稳定性，61 天且存在需求变化，不能替代独立测试。</p>
<h2>05　LightGBM 的风险与解释</h2>
{chart('04_tradeoff','图 4　分别加总各窗口低估与高估的单量，不允许相互抵消。每个图的纵轴单独设定。')}
{table(risk[risk.模型.isin(['M5','M6','M7','M8'])][['路线','模型','Pinball80','覆盖率','欠估量','超估量']])}
<p>对实际量 y 和预测 p，用 0.8 × max(y−p,0) + 0.2 × max(p−y,0) 逐窗取平均即 Pinball80，越低越好。覆盖率为实际量不高于预测的窗口比例。M8 两种粒度覆盖率分别为 79.78% 和 78.42%，接近目标，但最后 9 天分别升到 88.89% 和 96.30%。覆盖率不等于订单按时完成率。</p>
<p>小时 M8 相比 M6 把峰时欠预测率从 21.07% 降至 9.66%，但累计超估量从约 2,403 单增至 5,146 单，净高估 31.47%。建议把 Q80 用作增援压力测试。未模拟班次、排队和服务时间前，无法推断实际成本节省。</p>
{chart('05_gain','图 5　每次拟合先将各特征分裂增益归一化，再对 61 天取均值。各图展示三个目标平均占比最高的 7 项。')}
<p>小时 M6 最依赖 8 周同期均值，平均增益占比 45.5%。4 小时 M6 则以 8 周同期中位数居首，占 44.2%。7 天滚动标准差在两者均超过 10%。这些数值描述树的分裂选择，相关字段会分享或替代增益，不能解释为独立贡献或因果效应。建议下一阶段按组移除同期、波动和趋势字段，复核前 52 天及全期表现。</p>
<h2>06　放回同一排班时间轴</h2>
{chart('06_hourly','图 6　两条路线均按 1,464 个真实小时评分。每个 4 小时预测乘以前 8 周相同星期同一块内的小时占比，各位置累计量加一平滑。')}
{table(routes.reset_index())}
<p>4 小时 M6 拆分后小时 WAPE 为 31.08%，比直接小时 M6 低 0.79 个百分点，但峰时欠预测率高约 0.70 个百分点。两条路线都建议保留。拆分只使用预测块总量，逐块守恒。对 M8，分配后的小时量不再具备逐小时第 80 百分位的含义。</p>
{chart('07_days','图 7　复用上一阶段的两个诊断日，直接比较小时预测。纵轴分别缩放。')}
<p>5 月 17 日 16 时实际 72 单，M2、M6 和 M8 分别预测约 18、20.2、23.3 单。即使高分位模型也未覆盖这一尖峰。5 月 24 日需求回落时，M6 对部分时段仍有明显高估。建议在后续排班回放中观察临时增援、积压与闲置的取舍。</p>
<h2>07　审计与复现</h2>
<ul><li>逐行用原订单序列在每个历史截点重新截断，复算 428 个目标日的两套特征与验证期拆分比例。核查全部 122 个训练截点，标签结束时刻不晚于决策时刻。</li>
<li>4 月 1 日、5 月 1 日和 5 月 31 日，将未知标签增加 100,000 单，把不属于当日决策的未来特征置零，保留先前按历史复核的待预测特征。两种粒度共 30 次重训结果与原预测一致。</li>
<li>MAE 为平均绝对误差，RMSE 为均方误差开方。WAPE 为绝对误差总和除以实际总量，Bias 为预测合计减实际合计后除以实际合计。峰时以训练段 P90 冻结，实际超过 15 单/小时或 56 单/四小时，欠预测率为峰时正缺口总和除以峰时实际总量。分母为零留空。</li>
<li>预测文件中 latest_source_end 沿用阶段 2.3，仅表示历史同期基准的最新来源。机器学习训练标签上界见 audit.csv 的 latest_end。实际值 actual 只用于核对与评分。</li></ul>
<small>运行顺序　python -m src.ml　→　python -m src.ml_scores　→　python -m src.ml_report　｜　文字结论对应本次固定数据快照。</small></html>"""
(OUT/'report.html').write_text(html,encoding='utf8')
