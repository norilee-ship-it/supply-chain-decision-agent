"""阶段 2.2。运行 python -m src.features。只使用订单计数，不读取未来状态。"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
DEST = ROOT / 'data/features'
REPORT = ROOT / 'reports/features'
BEGIN = pd.Timestamp('2017-02-01')
STOP = pd.Timestamp('2018-08-29')


def inputs(h):
    # 限制读取列，整日缺失标志、确认时间、订单最终状态均不进入计算。
    times = ['start', 'end', 'as_of']
    frame = pd.read_csv(DATA / f'demand_{h}h.csv', parse_dates=times,
                        usecols=times + ['split', 'warmup', 'orders'])
    grid = pd.date_range(BEGIN, STOP, freq=f'{h}h', inclusive='left')
    assert grid.equals(pd.DatetimeIndex(frame.start))
    assert (frame.end == frame.start + pd.Timedelta(hours=h)).all()
    assert (frame.as_of == frame.start.dt.normalize() - pd.Timedelta(hours=8)).all()
    assert (frame.warmup == (frame.as_of < BEGIN + pd.Timedelta(weeks=8))).all()
    assert frame.orders.ge(0).all() and pd.api.types.is_integer_dtype(frame.orders)
    expected = np.select([frame.start < '2018-04-01', frame.start < '2018-06-01'],
                         ['train', 'validation'], default='test')
    assert (expected == frame.split).all()
    return frame


def snapshot(history, h, weekday, month):
    """只接收截至前一天 16 时的历史数组，返回次日所有时间箱的特征。"""
    n = 24 // h
    assert len(history) >= 56 * n
    slots = np.arange(n)
    hours = slots * h
    # 下标 len(history) 是截点开始的未知箱。距离目标日零点还有 8 小时。
    target = len(history) + 8 // h + slots
    values, dictionary = {}, []

    def add(name, x, logic, meaning):
        values[name] = np.broadcast_to(x, (n,))
        dictionary.append((name, logic, meaning))

    add('hour', hours, '目标窗口起始小时，四小时表取 0、4、8、12、16、20', '区分日内峰谷')
    add('weekday', weekday, '周一为 0，周日为 6', '捕捉每周节奏')
    add('month', month, '目标自然月，1 至 12', '探索月份效应，警惕与增长趋势混淆')
    add('weekend', int(weekday >= 5), '周六、日为 1', '表示周末需求差异')
    add('week_slot', weekday*n + slots, '星期编号 × 每日箱数 + 当天箱序号，从 0 开始', '区分周一早间和周日早间，按类别使用')
    for key, x, cycle, label in [('hour', hours, 24, '小时'), ('weekday', weekday, 7, '星期')]:
        for fn in [np.sin, np.cos]:
            add(f'{key}_{fn.__name__}', fn(2*np.pi*x/cycle),
                f'{fn.__name__}(2π × {label}编号 / {cycle})', '与另一分量配对，表达跨周期边界的邻近性')

    # lag24 不可用的行先换索引，再读取数组，避免先读真实未来值再遮盖。
    visible = target - n < len(history)
    add('lag24_known', visible.astype(int), '昨日同期窗口已结束为 1，否则为 0', '区分真实零单与历史回退')
    add('lag24_safe', history[np.where(visible, target-n, target-7*n)],
        '昨日同期可见则取其值，否则取上周同期', '兼顾近期变化与晚间信息缺口')
    for lag in [48, 168, 336]:
        add(f'lag{lag}', history[target-lag//h], f'目标起点前 {lag} 小时的同粒度订单量',
            '观察短期水平' if lag == 48 else '对照同星期、同时段的历史需求')

    # 每一行对应一个目标时间箱，每列代表向前回看几周。没有目标周本身。
    indices = target[:, None] - 7*n*np.arange(1, 9)
    assert indices.min() >= 0 and indices.max() < len(history)
    same = history[indices]
    for weeks in [4, 8]:
        window = same[:, :weeks]
        for op, fn, description, meaning in [
            ('mean', np.mean, '均值', '估计常规需求，4 周均值也可作基线'),
            ('median', np.median, '中位数', '降低单周尖峰的影响'),
            ('range', np.ptp, '最大值减最小值', '识别波动大的时段')]:
            add(f'same_{weeks}w_{op}', fn(window, axis=1),
                f'前 {weeks} 周同星期同起始时段的{description}', meaning)

    # 整天共用一个截点，因此这些统计在同一目标日内保持不变。
    for days in [7, 28]:
        past = history[-days*n:]
        for op, val, logic, meaning in [
            ('mean', past.mean(), '每箱均量', '估计近期需求水平'),
            ('std', past.std(ddof=0), '总体标准差', '衡量需求波动'),
            ('zero', (past == 0).mean(), '零订单箱占比', '衡量稀疏性'),
            ('max', past.max(), '单箱最大值', '提示近期峰值压力')]:
            add(f'roll_{days}d_{op}', val, f'截点前连续 {days} × 24 小时的{logic}', meaning)
    add('trend_gap', values['roll_7d_mean'] - values['roll_28d_mean'],
        '7 天每箱均量减 28 天每箱均量', '正值表示近期水平高于较长窗口，避免除零')
    return pd.DataFrame(values), dictionary


def shares(hour_history):
    """单独给排班接口准备拆分权重，绝不把目标块的真实总量当作输入。"""
    start = len(hour_history) + 8 - 168*np.arange(1, 9)
    pos = start[:, None] + np.arange(24)
    assert pos.min() >= 0 and pos.max() < len(hour_history)
    counts = hour_history[pos].sum(axis=0).reshape(6, 4)
    return (counts + 1) / (counts.sum(axis=1, keepdims=True) + 4)


def build(frame, h):
    orders = frame.orders.to_numpy()
    # 历史数组只切到首个未知窗口之前，保证最新可见箱的 end 等于 as_of。
    meta = frame.loc[~frame.warmup, ['start','end','as_of','split']].reset_index(drop=True)
    parts, ratios = [], []
    for row in meta.iloc[::24//h].itertuples():
        stop = int((row.as_of - BEGIN) / pd.Timedelta(hours=h))
        assert frame.end.iat[stop-1] == row.as_of
        history = orders[:stop]
        day, fields = snapshot(history, h, row.start.weekday(), row.start.month)
        parts.append(day)
        if h == 1:
            ratios.append(shares(history))
    x = pd.concat(parts, ignore_index=True)
    assert len(x) == len(meta) and np.isfinite(x.to_numpy()).all()
    x.index = pd.DatetimeIndex(meta.start)
    # 标签另存，start 仅用于对齐，禁止作为模型输入。
    meta['orders'] = frame.loc[~frame.warmup, 'orders'].to_numpy()
    return x, meta.set_index('start'), fields, ratios


def fit_rows(labels, cutoff, splits=('train',)):
    """回测拟合时二次过滤：即使属于训练段，尚未结束的目标也不能用于拟合。"""
    return labels.split.isin(splits) & (labels.end <= pd.Timestamp(cutoff))


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    one, four = inputs(1), inputs(4)
    assert np.array_equal(one.orders.to_numpy().reshape(-1, 4).sum(axis=1), four.orders)
    for h, frame in [(1, one), (4, four)]:
        x, y, fields, ratios = build(frame, h)
        if h == 1:
            weights = pd.DataFrame(np.vstack(ratios), index=x.index[::4],
                                   columns=[f'share_{j}' for j in range(4)])
            assert np.allclose(weights.sum(axis=1), 1) and (weights > 0).all().all()
            weights.to_csv(DEST/'shares_4h.csv')
            schema = fields
        else:
            assert schema == fields and weights.index.equals(x.index)
        x.to_csv(DEST/f'X_{h}h.csv')
        y.to_csv(DEST/f'labels_{h}h.csv')
        audit = y.assign(fallback=x.lag24_known.eq(0)).groupby('split', sort=False).agg(
            rows=('orders','size'), fallback=('fallback','sum'), first=('as_of','min'), last=('as_of','max'))
        audit.to_csv(REPORT/f'audit_{h}h.csv')
        print(h, x.shape, audit, sep='\n')
    (DEST/'feature_names.json').write_text(json.dumps(list(x.columns), indent=2), encoding='utf8')
    pd.DataFrame(fields, columns=['字段','构建逻辑','业务意义']).to_csv(
        REPORT/'dictionary.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
