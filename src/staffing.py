"""3.2 单仓滚动排班。运行 python -m src.staffing，不改写任何 2.6 数据。"""
from collections import deque
from itertools import combinations_with_replacement
from time import perf_counter
import json, hashlib
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint
from src import holdout as H

ROOT = H.ROOT
OUT = ROOT/'reports/staffing'
CFG = json.loads((ROOT/'configs/scenarios.json').read_text(encoding='utf8'))
BASE = CFG['base']
HR = pd.Timedelta(hours=1)
DATES = pd.date_range(H.DAYS[0]-7*24*HR, H.DAYS[-1])
# 班次按正式、临时，再按起班时间排序。费用只计一次，不能对 24 行重复加总。
ids, costs, masks = [], [], []
for kind, spec in CFG['shifts'].items():
    for start in spec['starts']:
        ids.append(f'{kind}_{start:02d}')
        costs.append(spec['cost'])
        masks.append([int(0 <= t-start < spec['duration'] and
                          t-start not in spec['break_offsets']) for t in range(24)])
A = np.array(masks).T
cost = np.array(costs)
reg = np.array([s.startswith('regular') for s in ids])
prod = BASE['productivity']
lam, gamma = BASE['backlog_cost'], BASE['terminal_cost']


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def integerize(values):
    """先按四小时总量四舍五入，再用最大小数余数分配；相同余数优先早时段。"""
    a = np.asarray(values, float).reshape(-1, 4)
    check(np.isfinite(a).all() and (a >= 0).all(), '需求必须非负且有限')
    out = np.floor(a).astype(int)
    for row, base in zip(a, out):
        count = int(np.floor(row.sum()+0.5))-base.sum()
        base[np.argsort(base-row, kind='stable')[:count]] += 1
    return out.ravel()


def prepare():
    # 核对上游冻结文件、输出摘要和时间截点，拒绝换列、错位或重复小时。
    H.verify()
    cover = pd.read_csv(ROOT/'data/processed/shift_coverage.csv')
    for key, ref in [('active', A), ('shift_cost', np.tile(cost,(24,1)))]:
        mat = cover.pivot(index='hour', columns='shift_id', values=key)
        check(set(mat)==set(ids) and np.array_equal(mat[ids].values, ref), key)
    path = H.FEED/'demand_hourly.csv'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    check(digest+'  '+path.name in (H.OUT/'forecast.sha256').read_text().splitlines(),'输入摘要异常')
    f = pd.read_csv(path, parse_dates=['start','end','as_of']).set_index('start')
    check(f.index.equals(pd.date_range(H.DAYS[0], periods=len(H.DAYS)*24, freq='h'))
          and (f.end==f.index+HR).all() and (f.as_of==f.index.normalize()-8*HR).all()
          and (f.version==H.C['version']).all(), '预测窗口错误')
    audit = pd.read_csv(H.OUT/'audit.csv',parse_dates=['day','latest_label_end','as_of'])
    for h in [1,4]:
        m = audit[audit.h==h]
        check(m.day.tolist()==list(H.DAYS) and (m.latest_label_end<=m.as_of).all()
              and (m.as_of==m.day-8*HR).all(),'训练越界')
    # 预热七天仅重建冻结的四小时 M6 和历史拆分权重。5 月不计测试分。
    x, meta, y, _ = H.build_inputs(4)
    hist = H.inputs(1).set_index('start').orders
    warm = []
    for day in DATES[:7]:
        cut = day-8*HR
        known = meta.end<=cut
        check(meta.end[known].max()==cut,'拟合标签截点')
        model = H.LGBMRegressor(objective=H.C['M6'], **H.C['lightgbm'])
        model.fit(x.loc[known],y.loc[known])
        target = pd.date_range(day, periods=6, freq='4h')
        pred = np.maximum(0, model.predict(x.loc[target]))
        weights = H.shares(hist.loc[hist.index+HR<=cut].values)
        warm.extend((pred[:,None]*weights).ravel())
    return np.r_[warm, f.primary.values].reshape(-1,24)


def solve(d, opening, K=None):
    """变量顺序 x[11], q[24], B[24], H, Z。SciPy 默认下界为零。"""
    n = len(ids)
    eye = np.eye(n+50)
    X, Q, B = eye[:n], eye[n:n+24], eye[n+24:n+48]
    wage, total = eye[-2:]
    rules = []
    def equal(row, rhs):
        rules.append(LinearConstraint(row, rhs, rhs))
    def upper(row, rhs):
        rules.append(LinearConstraint(row, -np.inf, rhs))
    # 式 4–6：用两个连续辅助变量记录工资、总成本，仅最小化 Z。
    equal(wage-cost@X, 0)
    equal(total-wage-lam*B.sum(axis=0)-gamma*B[-1], 0)
    upper(reg@X, BASE['regular_cap'])
    upper((~reg)@X, BASE['temp_cap'])
    upper(wage, BASE['budget'])
    # 式 7–9：B_t + q_t - B_(t-1) = D_t。首行将期初移到右侧。
    # B 非负已经保证 q 不超过待处理量，额外只需约束可用产能。
    upper(Q-prod*A@X, 0)
    equal(B+Q-np.vstack([np.zeros(n+50), B[:-1]]), d+np.r_[opening,np.zeros(23)])
    if K is not None:
        upper(B[-1],K)
    tic = perf_counter()
    res = milp(total, integrality=np.r_[np.ones(n+48),0,0], constraints=rules,
               options={'time_limit':10, 'mip_rel_gap':0.0})
    elapsed = perf_counter()-tic
    check(res.success and res.x is not None, str(res.message))
    integers = np.rint(res.x[:-2]).astype(int)
    check(np.max(abs(res.x[:-2]-integers))<1e-6 and min(integers)>=0,'整数域')
    x,q,b = np.split(integers,[n,n+24])
    check(abs(res.x[-2]-cost@x)<1e-6 and (K is None or b[-1]<=K),'工资或期末')
    return x,q,b,dict(status=res.status, gap=res.mip_gap, bound=res.mip_dual_bound,
                      objective=res.fun, seconds=elapsed, nodes=res.mip_node_count)


def options(n, limit):
    # 增加一个虚拟空班，代表没有用完的名额，组合枚举避免排列重复。
    return np.array([np.bincount(v,minlength=n+1)[:n]
                     for v in combinations_with_replacement(range(n+1),limit)])


def catalogue():
    r = options(sum(reg),BASE['regular_cap'])
    t = options(sum(~reg),BASE['temp_cap'])
    x = np.c_[np.repeat(r,len(t),axis=0),np.tile(t,(len(r),1))]
    x = x[x@cost<=BASE['budget']]
    return x@cost, (prod*A@x.T).copy()


def project(d, cap, opening):
    for orders, slots in zip(d, cap):
        opening = max(0, opening+orders-slots)
    return opening


def validate(d, opening, x, q, b, info, candidates):
    # 独立逐时重算队列，逐日检查人次、预算、产能、总量守恒和目标值。
    cap = prod*A@x
    check(x[reg].sum()<=BASE['regular_cap'] and x[~reg].sum()<=BASE['temp_cap']
          and x@cost<=BASE['budget'],'资源超限')
    waiting = opening
    for t in range(24):
        waiting += d[t]
        check(q[t]==min(waiting,cap[t]),'非工作保持或超产能')
        waiting -= q[t]
        check(waiting==b[t],'积压不守恒')
    check(q.sum()+b[-1]==opening+d.sum(),'总量不守恒')
    # 对所有合法班表同时推进队列。正惩罚下，固定人次时尽早完成不会更差。
    wages, capacities = candidates
    queue = np.full_like(wages,opening)
    score = wages.copy()
    for new, slots in zip(d,capacities):
        queue = np.maximum(0,queue+new-slots)
        score += lam*queue
    score += gamma*queue
    best = score.min()
    check(best==cost@x+lam*b.sum()+gamma*b[-1] and abs(best-info['objective'])<1e-5,'枚举不符')
    return best, (score==best).sum()


def run(forecasts, actual):
    """按事件时间推进。每张新班表锁定后，才揭示上一日最后八小时。"""
    queue = deque()  # 每单保留到达时刻，跨日不清零
    ledger, daily, hours = [], [], []
    candidates = catalogue()

    def execute(start, capacity, tail=False):
        # 只在回放层读取已经进入当前时间箱的订单；尾段不引入新单。
        arrivals = 0 if tail else int(actual.loc[start])
        queue.extend([start]*arrivals)
        done = min(len(queue),capacity)
        for _ in range(done):
            origin = queue.popleft()
            ledger.append((origin,start+HR,int((start+HR-origin)/HR)))
        if not tail:
            hours[-24+start.hour].update(actual=arrivals, completed=done, backlog=len(queue))

    for i, day in enumerate(DATES):
        cut = day-8*HR
        seen = len(queue)
        # 此时钟点为前一日16时，最近已回放的是15–16时。不要把午夜真实积压传给求解器。
        opening = project(prev[16:],slots[16:],seen) if i else 0
        d = integerize(forecasts[i])
        x,q,b,info = solve(d,opening)
        best,ties = validate(d,opening,x,q,b,info,candidates)
        if i:
            for k in range(8):
                execute(cut+k*HR,slots[k+16])
        slots = prod*A@x
        prev = d
        daily.append(dict(day=day,as_of=cut,phase='test' if i>=7 else 'warmup',
                          seen16=seen,opening=opening,real_open=len(queue),
                          **dict(zip(ids,x)),regular=x[reg].sum(),temp=x[~reg].sum(),
                          wages=cost@x,forecast=d.sum(),capacity=slots.sum(),
                          plan_end=b[-1],enumerated=best,ties=ties,**info))
        hours.extend(dict(start=day+t*HR,as_of=cut,raw=forecasts[i,t],demand=d[t],
                          active=slots[t]//prod,capacity=slots[t],planned=q[t],plan_queue=b[t])
                     for t in range(24))
        for t in range(16):
            execute(day+t*HR,slots[t])
    for t in range(16,24):
        execute(day+t*HR,slots[t])
    # 固定收尾规则：1个00时临时班，四小时最多20单。未完工订单仍在分母。
    for t in range(4):
        execute(DATES[-1]+(24+t)*HR, prod, True)
    ledger.extend((origin,pd.NaT,np.nan) for origin in queue)
    jobs = pd.DataFrame(ledger,columns=['arrival','finish','hours'])
    test = jobs[jobs.arrival>=H.DAYS[0]].copy()
    test['on_time'] = test.hours<=CFG['service_hours']
    hourly = pd.DataFrame(hours).set_index('start')
    days = pd.DataFrame(daily).set_index('day')
    grouped = hourly.resample('D')
    days['orders'] = grouped.actual.sum()
    days['end_backlog'] = grouped.backlog.last()
    days['waiting_cost'] = grouped.backlog.sum()*lam
    days['terminal_cost'] = days.end_backlog*gamma
    days['replay_cost'] = days.wages+days.waiting_cost+days.terminal_cost
    days['service'] = test.groupby(test.arrival.dt.normalize()).on_time.mean()
    # 独立对账：真实积压 = 累计到达 - 累计完成，服务率按到达日归属。
    check(((hourly.actual-hourly.completed).cumsum()==hourly.backlog).all(),'回放队列异常')
    check(len(test)==hourly.loc[H.DAYS[0]:].actual.sum(),'服务分母异常')
    return days,hourly,test


def main():
    forecasts = prepare()
    actual = H.inputs(1).set_index('start').orders.loc[DATES[0]:]
    ref = pd.read_csv(H.OUT/'actual_1h.csv',parse_dates=['start']).set_index('start').actual
    check(actual.loc[H.DAYS[0]:].equals(ref),'回放原始标签不一致')
    days,hours,jobs = run(forecasts,actual)
    OUT.mkdir(exist_ok=True,parents=True)
    # 对外班表剔除事后真值；完整诊断另存，禁止回灌。
    days.loc[H.DAYS,['as_of']+ids+['wages']].to_csv(OUT/'schedule.csv')
    days.to_csv(OUT/'audit_daily.csv')
    hours.to_csv(OUT/'audit_hourly.csv')
    jobs.to_csv(OUT/'fifo.csv',index=False)
    print('已核验',len(days),'天；测试订单',len(jobs),'达标',jobs.on_time.sum())


if __name__=='__main__':
    main()

