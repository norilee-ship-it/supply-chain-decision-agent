"""2.3 双粒度基准回测。项目根目录运行 python -m src.baselines。"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/baselines'
BEGIN, FIRST, END = map(pd.Timestamp, ['2017-02-01','2018-04-01','2018-06-01'])
MODELS = ['M0','M1','M2','M3']
COLS = ['lag168','same_4w_mean','same_8w_mean','same_4w_median']
DAYS = pd.date_range(FIRST, END, inclusive='left')


def load(h):
    # 只读训练和验证期间的下单数。按完整网格核对行数，测试期不参与任何计算。
    idx = pd.date_range(BEGIN, END, freq=f'{h}h', inclusive='left')
    df = pd.read_csv(ROOT/f'data/processed/demand_{h}h.csv', nrows=len(idx),
                     usecols=['start','end','orders','split'], parse_dates=['start','end'])
    assert idx.equals(pd.DatetimeIndex(df.start))
    assert (df.end == df.start + pd.Timedelta(hours=h)).all()
    assert (df.split == np.where(idx < FIRST, 'train','validation')).all()
    assert df.orders.ge(0).all()
    return df.set_index('start').orders


def predict(history, day, h):
    """每列对应一周，按目标时刻回溯同星期同一时段，不需要估计模型参数。"""
    cutoff = day - pd.Timedelta(hours=8)
    step = pd.Timedelta(hours=h)
    # 先按窗口结束时间截断。截点之后的订单不会传给统计函数。
    visible = history.loc[history.index + step <= cutoff]
    assert visible.index.max() + step == cutoff
    target = pd.date_range(day, periods=24//h, freq=step)
    past = np.column_stack([visible.loc[target - pd.Timedelta(weeks=k)].values
                            for k in range(1,9)])
    pred = pd.DataFrame({'M0':past[:,0], 'M1':past[:,:4].mean(axis=1),
                         'M2':past.mean(axis=1), 'M3':np.median(past[:,:4], axis=1)},
                        index=target)
    pred.index.name = 'start'
    pred['as_of'] = cutoff
    pred['latest_source_end'] = target - pd.Timedelta(weeks=1) + step
    assert (pred.latest_source_end <= cutoff).all()
    # 仅用于四小时预测向下分配。按前八周小时量加一平滑，零历史时自动均分。
    if h == 1:
        counts = past.sum(axis=1).reshape(6,4) + 1
        pred['weight'] = (counts/counts.sum(axis=1,keepdims=True)).ravel()
    return pred


def replay(series, h):
    snapshots = [predict(series, day, h) for day in DAYS]
    pred = pd.concat(snapshots)
    # 所有截点均生成预测后才连接真实标签，保留小数以免人为引入舍入偏差。
    pred['actual'] = series.reindex(pred.index)
    assert pred.index.is_unique and np.isfinite(pred[MODELS+['actual']]).all().all()
    return pred


def convert(one, four):
    """同一单位比较：模型输出先转换，真实总量绝不用于拆分。"""
    summed = one[MODELS].resample('4h').sum()
    assert summed.index.equals(four.index)
    assert np.array_equal(one.actual.resample('4h').sum(), four.actual)
    hourly = np.repeat(four[MODELS].values, 4, axis=0)
    flat = pd.DataFrame(hourly/4, index=one.index, columns=MODELS)
    prof = pd.DataFrame(hourly*one.weight.values[:,None], index=one.index, columns=MODELS)
    for f in [flat,prof]:
        np.testing.assert_allclose(f.resample('4h').sum(), four[MODELS])
    return {'小时直预测':one[MODELS], '四小时均分':flat, '四小时按历史拆分':prof,
            '四小时直预测':four[MODELS], '小时预测求和':summed}


def metrics(y, p, threshold):
    # WAPE 先汇总绝对误差再除以总单量，避免零单窗口导致逐点百分比失效。
    error = p-y
    peak = y > threshold
    def rate(num, den):
        return 100*num/den if den else np.nan
    return dict(窗口数=len(y), 订单量=y.sum(), 预测量=p.sum(), MAE=error.abs().mean(),
                RMSE=np.sqrt((error**2).mean()), WAPE=rate(error.abs().sum(),y.sum()),
                Bias=rate(error.sum(),y.sum()), 峰时数=peak.sum(),
                峰时欠预测率=rate((-error[peak]).clip(lower=0).sum(),y[peak].sum()))


def evaluate(routes, truth, limits):
    rows, daily = [], []
    for route, frame in routes.items():
        h = 1 if len(frame) == len(truth[1]) else 4
        y = truth[h]
        assert frame.index.equals(y.index)
        idx = y.index
        masks = {'全期':np.ones(len(y),bool),'4月':idx.month==4,'5月':idx.month==5,
                 '工作日':idx.day_of_week<5, '周末':idx.day_of_week>=5}
        masks.update({f'{k:02}时段':idx.hour//4==k//4 for k in range(0,24,4)})
        for name, p in frame.items():
            for label, mask in masks.items():
                rows.append(dict(粒度=h, 路线=route, 模型=name, 分组=label,
                                 **metrics(y[mask], p[mask], limits[h])))
            # 日得分仍按窗计算误差，防止同一天内正负误差抵消。
            day = pd.DataFrame({'实际':y,'预测':p,'绝对误差':(p-y).abs()}).resample('D').sum()
            day['WAPE'] = 100*day.绝对误差/day.实际.replace(0,np.nan)
            daily.append(day.assign(路线=route, 模型=name).rename_axis('日期').reset_index())
    return pd.DataFrame(rows), pd.concat(daily,ignore_index=True)


def paired(daily):
    """成对重抽连续 7 天，保留周内相关性。仅检查排序稳定性，不做显著性宣称。"""
    rng = np.random.default_rng(23)
    n = len(DAYS)
    # 循环抽样使每一天有相同入样机会。所有方案共享每次抽到的日期。
    picks = (rng.integers(0,n,(5000,(n+6)//7,1)) + np.arange(7)) % n
    picks = picks.reshape(5000,-1)[:,:n]
    rows = []
    for route, part in daily.groupby('路线'):
        a = part.pivot(index='日期',columns='模型',values='绝对误差')
        total = part[part.模型=='M0'].set_index('日期').loc[a.index,'实际'].values
        best = a.sum().idxmin()
        for model in MODELS:
            diff = (a[model]-a[best]).values
            sim = 100*diff[picks].sum(axis=1)/total[picks].sum(axis=1)
            lo, hi = np.quantile(sim,[.025,.975])
            rows.append([route,best,model,100*diff.sum()/total.sum(),lo,hi,
                         (diff<0).sum(),(diff==0).sum(),(diff>0).sum()])
    # 额外比较最终用于排班的两个候选，固定以小时 M2 为参照。
    ref = daily[(daily.路线=='小时直预测') & (daily.模型=='M2')].set_index('日期')
    alt = daily[(daily.路线=='四小时按历史拆分') & (daily.模型=='M0')].set_index('日期')
    diff = (alt.绝对误差-ref.绝对误差).values
    sim = 100*diff[picks].sum(axis=1)/ref.实际.values[picks].sum(axis=1)
    rows.append(['跨路线','小时M2','拆分M0',100*diff.sum()/ref.实际.sum(),
                 *np.quantile(sim,[.025,.975]),(diff<0).sum(),(diff==0).sum(),(diff>0).sum()])
    return pd.DataFrame(rows,columns='路线 参照 模型 WAPE差 下界 上界 胜 平 负'.split())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = {h:load(h) for h in (1,4)}
    np.testing.assert_array_equal(raw[1].resample('4h').sum(),raw[4])
    # 训练段 P90 冻结为评估阈值，验证标签只用于事后打分。
    limits = {h:s[s.index<FIRST].quantile(.9) for h,s in raw.items()}
    one, four = [replay(raw[h],h) for h in (1,4)]
    routes = convert(one,four)
    scores, daily = evaluate(routes,{1:one.actual,4:four.actual},limits)
    for h, df in [(1,one),(4,four)]:
        df.to_csv(OUT/f'predictions_{h}h.csv')
    for name, df in [('scores',scores),('daily',daily),('paired',paired(daily))]:
        df.to_csv(OUT/f'{name}.csv',encoding='utf-8-sig',index=False)
    print(limits)
    print(scores[scores.分组=='全期'].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
