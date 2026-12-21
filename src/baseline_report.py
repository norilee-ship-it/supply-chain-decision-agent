"""读取阶段 2.3 回测结果，绘制图表并导出离线中文报告。"""
import base64
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from src.baselines import OUT, MODELS, np, pd

mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#ccd6dc','axes.titleweight':'bold','axes.titlepad':12,
    'text.color':'#183652','axes.labelcolor':'#183652','axes.titlecolor':'#183652'})
blue,teal,red,gold = '#265782','#008379','#bc482b','#db9030'
colors = [blue,'#83aaca',teal,'#a699af']
s = pd.read_csv(OUT/'scores.csv')
full = s[s.分组=='全期']
d = pd.read_csv(OUT/'daily.csv',parse_dates=['日期'])
p = pd.read_csv(OUT/'predictions_1h.csv',parse_dates=['start']).set_index('start')
direct = ['小时直预测','四小时直预测']
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=155,bbox_inches='tight')
    plt.close(fig)

def panels(height=3.7):
    fig, axes = plt.subplots(1,2,figsize=(12,height),layout='constrained')
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e1ebef')
    return fig,axes

fig,axes = panels()
for ax,route in zip(axes,direct):
    frame = full[full.路线==route]
    bars = ax.bar(MODELS,frame.WAPE,color=colors,width=.62)
    ax.bar_label(bars,fmt='%.3f',padding=4)
    ax.set(title=route,ylabel='WAPE (%)',ylim=(0,47))
save(fig,'01_models')

fig,axes = panels()
for ax,route in zip(axes,direct):
    part = s[(s.路线==route)&s.分组.isin(['4月','5月'])]
    for j,m in enumerate(MODELS):
        sub = part[part.模型==m]
        ax.plot(sub.分组,sub.WAPE,marker='o',color=colors[j],lw=2,label=m)
    ax.set(title=route, ylabel='WAPE (%)',ylim=(10,51),xlim=(-.25,1.25))
    ax.legend(ncol=2,frameon=False,loc='upper left')
save(fig,'02_months')

fig,axes=plt.subplots(2,1,figsize=(12,5.8),layout='constrained',sharex=True)
ax,route=axes[0],direct[0]
data = d[(d.路线==route)&(d.模型=='M2')]
ax.plot(data.日期,data.实际,label='实际日总量',color=blue,lw=1.8)
for m,col in [('M0',gold),('M2',teal)]:
    z = d[(d.路线==route)&(d.模型==m)]
    ax.plot(z.日期,z.预测,label=m+' 日总量',color=col,ls='--',lw=1.6)
ax.axvspan(pd.Timestamp('2018-05-23'),pd.Timestamp('2018-05-31'),alpha=.09,color=red)
ax.set(ylabel='单 / 日',ylim=(0,490))
ax.legend(ncol=3,loc='upper left',frameon=False)

ax=axes[1]
for route,col in zip(direct,[teal,blue]):
    z=d[(d.路线==route)&(d.模型=='M2')]
    # 先合计连续七天误差和单量，再做除法，不对日百分比做简单平均。
    ax.plot(z.日期,100*z.绝对误差.rolling(7).sum()/z.实际.rolling(7).sum(),color=col,label='M2 '+route)
ax.set(ylabel='过去 7 天 WAPE (%)',ylim=(0,115))
ax.legend(frameon=False,ncol=2)
ax.xaxis.set_major_formatter(md.DateFormatter('%m-%d'))
for ax in axes:
    ax.grid(axis='y',color='#e1ebef')
    ax.margins(x=.01)
save(fig,'03_drift')

fig,axes=panels()
for ax,metric,desc in zip(axes,['WAPE','峰时欠预测率'],['全部小时 WAPE','峰时欠预测率']):
    for j,route in enumerate(['小时直预测','四小时均分','四小时按历史拆分']):
        ax.bar(np.arange(4)+(j-1)*.25,full[full.路线==route][metric],width=.24,
               color=[blue,'#b5c7d5',teal][j],label=route)
    ax.set(xticks=range(4),xticklabels=MODELS,title=desc,ylabel='%',ylim=(0,49 if metric=='WAPE' else 34))
    ax.legend(fontsize=8,frameon=False,ncol=3,loc='upper center')
save(fig,'04_routes')

fig,axes=panels()
for ax,day,title in zip(axes,['2018-05-17','2018-05-24'],['5 月 17 日  /  峰值低估','5 月 24 日  /  总量高估']):
    z=p.loc[day]
    ax.bar(z.index.hour,z.actual,color='#a0bcd2',label='实际')
    ax.plot(z.index.hour,z.M2,color=teal,lw=2,marker='.',label='M2 小时直预测')
    ax.set(title=title,xticks=range(0,24,2),xlabel='起始小时',ylabel='单 / 小时')
    ax.legend(frameon=False,loc='upper left',fontsize=9)
save(fig,'05_cases')

fig,axes=panels()
for ax,key,title,col in zip(axes,['WAPE','MAE'],['相对误差  /  WAPE (%)','绝对误差  /  MAE (单/小时)'],[blue,teal]):
    part=s[(s.模型=='M2')&(s.路线==direct[0])&s.分组.str.endswith('时段')]
    bars=ax.bar(part.分组.str[:2],part[key],color=col,width=.64)
    ax.set(title=title,xlabel='四小时时段起点',ylim=(0,part[key].max()*1.2))
    ax.bar_label(bars,fmt='%.2f',padding=3)
save(fig,'06_slots')
# 文字解读对应项目固定的 2018 年 4–5 月快照，若更换时间范围应重新核对。
def chart(key, caption):
    data=base64.b64encode((OUT/(key+'.png')).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'

def table(frame):
    return '<div>'+frame.to_html(index=False,border=0,float_format=lambda v:f'{v:.3f}')+'</div>'

native=full[full.路线.isin(direct)][['路线','模型','MAE','RMSE','WAPE','Bias','峰时欠预测率']]
monthly=s[s.路线.isin(direct)&s.分组.isin(['4月','5月','工作日','周末'])].pivot(
    index=['路线','模型'],columns='分组',values='WAPE').reset_index()
hourly=full[full.粒度==1].pivot(index='模型',columns='路线',values='WAPE').reset_index()
pairs=pd.read_csv(OUT/'paired.csv')
compare=pairs[(pairs.路线.isin(direct+['跨路线']))&(pairs.参照!=pairs.模型)]
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>订单预测基线与滚动回测｜阶段 2.3</title>
<style>
body{{margin:auto;max-width:1020px;padding:3vw;color:#19334b;font:16px/1.85 "Microsoft YaHei",sans-serif}}
header{{background:#133451;color:white;padding:4%;border-radius:14px}}h1{{font-size:clamp(24px,4vw,36px);line-height:1.4}}
h2{{border-top:2px solid #087d79;margin-top:2em;padding-top:14px;font-size:23px}}strong,figcaption{{color:#00736f}}
aside{{padding:18px;background:#eaf6f5;border-left:5px solid #008581;margin:20px 0}}
figure{{margin:24px 0;break-inside:avoid}}img,table{{width:100%}}figcaption,small{{font-size:14px}}
div{{overflow:auto}}table{{border-collapse:collapse;white-space:nowrap;font-size:14px}}th,td{{padding:7px;text-align:right;border-bottom:1px solid #dae6eb}}th{{background:#eef5f8}}td:first-child,th:first-child{{text-align:left}}
li{{margin:9px 0}}@media print{{body{{font-size:11pt}}h2{{break-after:avoid}}header{{color:black}}table{{font-size:9pt}}tr{{break-inside:avoid}}}}
</style><header>OLIST　 /　供应链智能决策助手　 /　阶段 2.3
<h1>次日订单预测，回看几周更合适？</h1>
验证期 2018.04.01 — 05.31　 ·　61 次日滚动决策　 ·　13,812 笔真实订单</header>
<aside><strong>建议把小时级 M2 作为后续模型的主要对照，保留 4 小时 M0 与 M2。</strong>
按小时直接预测，8 周均值的 WAPE 为 35.30%，比上周同期低 6.22 个百分点。按 4 小时预测，上周同期与 8 周均值在全期几乎持平。若要支持逐小时排班，4 小时 M0 按历史比例拆分也值得保留，其峰时缺口更小，但优势随月份变化。</aside>
<h2>01　回测如何还原每天的决策</h2>
<p>使用 <a href="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce">Olist 公开订单</a>，沿用原始下单时间、包含最终取消订单。每笔只计一次，按零点对齐的左闭右开窗口汇总。平台订单只能作为需求信号，尚未映射为实际仓内任务。</p>
<p>每天 16 时预测次日 00–24 时，首个决策是 3 月 31 日 16 时，最后一个是 5 月 30 日 16 时。一次生成 24 个小时或 6 个四小时预测，日内不修订。共计 1,464 个小时、366 个四小时块，两者订单量逐块核对一致。</p>
<ul><li><b>M0 上周同期</b>　取目标时间向前 7 天同一窗口的订单量。对最近一周变化反应快，也容易复制单周异常。</li>
<li><b>M1 近 4 周均值</b>　取前 1 至 4 周同一窗口的算术均值，减少单周噪声。</li>
<li><b>M2 近 8 周均值</b>　将历史扩展至 8 周。更平滑，遇到需求快速转向时可能跟不上。</li>
<li><b>M3 近 4 周中位数</b>　4 个观测排序后取中间两个的均值，降低孤立极值的影响。</li></ul>
<p>四个方案无需拟合参数。举例来说，预测 4 月 1 日 20–24 时，最近来源为 3 月 25 日 20–24 时，最远为 2 月 4 日同一窗口。之后每天只使用截点前已完整结束的箱，允许已发生的验证期订单进入后续历史。全程保留小数，测试期从 6 月 1 日开始，未用于本阶段评分或选模。</p>
<h2>02　分粒度比较预测误差</h2>
{chart('01_models','图 1　各粒度内比较 WAPE，越低越好。横跨粒度时必须先统一评价窗口。')}
{table(native)}
<small>MAE 和 RMSE 单位为单/窗口，其余三项为百分数。Bias 正值代表总量高估。峰时欠预测率只累计峰时的正缺口。</small>
<p><strong>小时级。</strong> M2 在 MAE、RMSE、WAPE 和峰时欠预测率上均为四种直预测中最低。比 M0 的 WAPE 相对下降约 15%，但仍高估总量 5.20%。M3 的总量偏差较小，逐小时绝对误差却高于 M2。</p>
<p><strong>4 小时级。</strong> M0 和 M2 的绝对误差总和只差 1 单。M0 的峰时欠预测率较低，M2 的 RMSE 低 0.85 单/块，说明两者在大误差和高峰缺口之间各有取舍。M3 未表现出全期优势。</p>
<h2>03　月份变化比模型间的小差距更值得注意</h2>
{chart('02_months','图 2　每个月单独汇总误差。线段只连接两个月度结果。')}
{table(monthly)}
<small>表内均为 WAPE（%）。工作日按周一至周五定义，未另作法定节假日调整。</small>
{chart('03_drift','图 3　上图为日总量，淡红色标出 5 月 23–31 日。下图按最近 7 天逐窗累计绝对误差，满 7 天后开始显示。')}
<p>小时 M2 的 WAPE 从 4 月的 27.76% 上升到 5 月的 42.91%。4 小时 M2 在 4 月领先 M0，5 月次序反转。5 月 23–31 日实际仅 1,114 单，M2 预测约 2,208 单，连续 9 天高估，占整个验证期小时 M2 绝对误差的 23.1%。同一时期 M0 预测 1,772 单。这里只观察到下单记录下降，无法区分需求变化与数据记录异常。</p>
<h2>04　把不同预测路线放回同一小时比较</h2>
<p>将 4 小时的<b>预测量</b>分别均分、按前 8 周相同星期同块的小时占比拆分。每个位置的历史累计量加 1，再除以块累计量加 4。四项权重之和为 1，未使用目标块真实总量。下表三列都按相同的 1,464 个小时计算 WAPE（%）。</p>
{table(hourly)}
{chart('04_routes','图 4　统一到小时后，右图专看超过 15 单的小时。峰时缺口低表示高峰需求被低估的程度较小。')}
<p>4 小时 M0 按历史拆分后 WAPE 为 35.244%，小时 M2 为 35.299%，相差仅 0.055 个百分点。前者峰时欠预测率为 21.15%，后者为 22.88%。该指标没有考虑空闲成本，尚不能推断哪种方案的实际排班更省钱。</p>
<p>小时求和与直接预测 4 小时的 M0、M1、M2 逐块完全一致，因为求和与均值可以交换顺序。M3 的中位数没有这一性质，小时求和后 4 小时 WAPE 为 26.68%，直接预测为 27.05%。M2 用同一组 8 周数据求块总量和小时占比，若去掉加一平滑且历史非空，就会还原小时均值。因此两条 M2 路线结果接近有数学原因。</p>
<h2>05　领先幅度是否稳定</h2>
{table(compare)}
<p>同一天配对，比较对象减参照的 WAPE 差以百分点计。胜、平、负按当日逐窗绝对误差之和判定。重复 5,000 次循环分块抽样，每次用连续 7 天为一块拼成 61 天，固定随机种子 23。上下界为差值的 2.5% 与 97.5% 分位数，仅用于观察排序对样本的敏感性。验证期短、存在水平变化且参照在同一时期选取，不能视作独立测试结论。</p>
<p>小时 M2 有 49 天优于 M0。4 小时 M2 有 33 天优于 M0，但全期 WAPE 略高。跨路线的拆分 M0 只在 25 天优于小时 M2，差值区间跨零，少数大误差日会改变排序。建议两者都保留到后续评估。</p>
<h2>06　误差在哪里影响排班</h2>
{chart('05_cases','图 5　按小时 M2 的日绝对误差与日 WAPE 选取案例。左右两图纵轴不同。')}
<p>5 月 17 日 16 时真实 72 单，M2 预测 18 单，单小时少估 54 单。当天实际 228 单，合计预测 262.5 单。日总量偏高与局部短缺可以同时发生。5 月 24 日全天仅 114 单，预测 259.25 单，逐小时 WAPE 达 127.85%。两天均保留在评分中。</p>
{chart('06_slots','图 6　小时 M2 分时段评分。横轴 04 指 04–08 时内的小时样本，未先汇总成四小时量。')}
<p>04–08 时 WAPE 高达 75.64%，MAE 仅 0.97 单。20–24 时 MAE 为 4.55 单、峰时欠预测率为 25.94%。若以缓解排班压力为目标，应优先复核晚间峰值，同时留意凌晨小分母放大的相对误差。</p>
<h2>07　复核口径与下一步</h2>
<ul><li>令误差为预测减实际。MAE 为绝对误差均值，RMSE 为均方误差开方。WAPE 为绝对误差总和除以实际总量，Bias 为误差总和除以实际总量。各分组独立汇总，未平均日百分比。</li>
<li>以训练段 2017 年 2 月至 2018 年 3 月的 P90 固定峰值门槛。实际大于 15 单的 323 个小时或大于 56 单的 107 个四小时块为峰时。欠预测率为峰时累计 max(实际−预测, 0) 除以峰时实际总量。分母为零时留空。</li>
<li>防泄漏测试对每个截点分别将未结束的箱及此后所有箱加 100,000 单，再删除这些箱重算。两种情况下预测和分配权重均一致。独立核对阶段 2.2 特征、聚合守恒和标签扰动，预测输出包含决策时间与最新来源结束时间。</li>
<li>下一阶段使用相同的截点与样本对比机器学习模型。先检验短期趋势和历史波动能否缓解 5 月下旬的持续高估，再单独检查晚间峰值。验证期只能用于方案选择，固定方案后再评估测试期。</li></ul>
<small>复现入口　python -m src.baselines　 /　python -m src.baseline_report　 /　python -m pytest -q tests/test_baselines.py</small></html>"""
(OUT/'report.html').write_text(html,encoding='utf8')
