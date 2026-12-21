"""阶段 3.2 事后分析，禁止由排班模块反向调用。"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from src.staffing import OUT, H, pd, np, catalogue, ids

plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei'], 'axes.unicode_minus':False,
                     'font.size':12,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#CBD5DF','text.color':'#19334A',
                     'xtick.color':'#415668','ytick.color':'#415668'})
blue,teal,orange = '#245188','#008377','#C45328'
d = pd.read_csv(OUT/'audit_daily.csv',index_col=0,parse_dates=[0]).loc[H.DAYS].copy()
h = pd.read_csv(OUT/'audit_hourly.csv',index_col=0,parse_dates=[0]).loc[H.DAYS[0]:]
j = pd.read_csv(OUT/'fifo.csv',parse_dates=['arrival','finish'])
# 乐观松弛：忽略到达时刻，即使清晨尚无任务，也假定全天产能都能利用。
limit = catalogue()[1].sum(axis=0).max()
minimum = 0
records = []
for day,row in d.iterrows():
    # 有至少一天满产的旧单排在前方时，当天 00–20 时到达的任务必定超时。
    number = h.loc[day:day+pd.Timedelta(hours=20),'actual'].sum() if minimum>=limit else 0
    records.append((day,minimum,number))
    minimum = max(0,minimum+row.orders-limit)
lower = pd.DataFrame(records,columns=['day','min_open','certain_late']).set_index('day')
lower.to_csv(OUT/'capacity_bound.csv')
assert (lower.min_open<=d.real_open).all()
assert lower.certain_late.sum() <= (~j.on_time).sum()
print(limit,lower.certain_late.sum(),j.on_time.mean(),len(j),d.wages.sum())

def finish(name):
    plt.tight_layout(pad=.5)
    plt.savefig(OUT/(name+'.png'),dpi=185,bbox_inches='tight')
    plt.close()


def timeplot(ax, items, label):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#E1E9EF')
    for series, color, text, style in items:
        ax.plot(d.index,series,style,color=color,lw=2,label=text)
    ax.legend(frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(0,1),borderaxespad=0)
    ax.set_ylabel(label)
    ax.xaxis.set_major_locator(md.DayLocator(bymonthday=[1,11,21]))
    ax.xaxis.set_major_formatter(md.DateFormatter('%m/%d'))
    ax.margins(x=.01)

fig,axes=plt.subplots(2,1,figsize=(10,5.6))
timeplot(axes[0],[(d.orders,blue,'实际到达','-'),(d.forecast,orange,'计划需求','--'),
                  (d.capacity,teal,'可用产能','-')],'单 / 天')
timeplot(axes[1],[(100*d.service,blue,'按到达日统计的 4 小时完成率','-'),
                  (np.full(len(d),95),orange,'目标 95%','--')],'%')
finish('01_service')
fig,ax=plt.subplots(figsize=(10,3.6))
timeplot(ax,[(d.real_open,blue,'回放期初积压','-'),(lower.min_open,teal,'乐观下限','--'),
             (np.full(len(d),limit),orange,'单日产能上限','--')],'单')
ax.fill_between(d.index,0,lower.min_open,where=lower.min_open>=limit,color=orange,alpha=.1)
finish('02_bound')
fig,ax=plt.subplots(figsize=(10,3.8))
g=h.groupby(h.index.hour)[['actual','capacity','completed']].mean()
ax.bar(g.index,g.capacity,color='#B7DAD6',label='平均产能')
ax.plot(g.actual,color=orange,marker='o',ms=4,label='平均到达')
ax.plot(g.completed,color=blue,lw=2,label='平均完成')
ax.set_xticks(range(24))
ax.set_xlabel('起始小时')
ax.set_ylabel('单 / 小时')
ax.legend(frameon=False,ncol=3)
finish('03_hour')
fig,ax=plt.subplots(figsize=(10,4))
a=h.iloc[:24]
ax.bar(range(24),a.capacity,color='#B7DAD6',label='锁定产能')
for key,color,label,style in [('demand',blue,'计划需求','--'),('actual',orange,'实际到达','-'),
                              ('backlog','#834787','小时末积压','-')]:
    ax.plot(range(24),a[key],style,color=color,label=label,lw=2)
ax.legend(frameon=False,ncol=2)
ax.set_xticks(range(24))
ax.set_xlabel('6 月 1 日起始小时')
ax.set_ylabel('单')
finish('04_case')
fig,ax=plt.subplots(figsize=(10,4.1))
m=ax.imshow(d[ids].T,aspect='auto',interpolation='nearest',cmap='GnBu',vmin=0,vmax=6)
ax.set_yticks(range(11),[('正式 ' if s.startswith('reg') else '临时 ')+s[-2:] for s in ids])
ax.set_xticks(range(0,89,10),d.index[::10].strftime('%m/%d'))
fig.colorbar(m,ax=ax,label='人次',pad=.02)
finish('05_shifts')


# 末日后的固定临时班单独计费。每个小时末仍未完成的订单再累计一次等待成本。
from src.staffing import CFG, lam
end = d.index[-1]+pd.Timedelta(days=1)
left = [int((j.finish.isna() | (j.finish>end+pd.Timedelta(hours=t))).sum()) for t in range(1,5)]
tail_pay = CFG['shifts']['temp']['cost']
pd.Series(dict(days=len(d), orders=len(j), on_time=j.on_time.sum(),
               service=j.on_time.mean(), service_upper_bound=1-lower.certain_late.sum()/len(j),
               planning_objective=d.objective.sum(), wages=d.wages.sum(),
               waiting=d.waiting_cost.sum(), terminal=d.terminal_cost.sum(),
               tail_wages=tail_pay, tail_waiting=sum(left)*lam, residual=left[-1],
               total_with_tail=d.replay_cost.sum()+tail_pay+sum(left)*lam),
          name='value').to_csv(OUT/'summary.csv',index_label='metric')
