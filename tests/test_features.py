"""在项目根目录先运行 python -m src.features，再运行 python -m pytest -q。"""
import json
import numpy as np
import pandas as pd
import pytest
from src.features import DEST, inputs, build, fit_rows


def read(h):
    x = pd.read_csv(DEST/f'X_{h}h.csv', index_col='start', parse_dates=['start'])
    y = pd.read_csv(DEST/f'labels_{h}h.csv', index_col='start', parse_dates=['start','end','as_of'])
    return x, y


@pytest.mark.parametrize('h', [1, 4])
def test_schema(h):
    x, y = read(h)
    assert x.columns.tolist() == json.loads((DEST/'feature_names.json').read_text())
    assert set(x.columns).isdisjoint({'orders','split','as_of','end','start','approvals','warmup'})
    assert x.shape == (517*24//h, 29) and np.isfinite(x.values).all()
    assert x.index.is_unique and x.index.equals(y.index)
    raw = inputs(h).set_index('start')
    pd.testing.assert_frame_equal(y, raw.loc[~raw.warmup, y.columns])
    assert (y.groupby(y.index.normalize()).as_of.nunique() == 1).all()
    assert np.array_equal(x.hour, x.index.hour)
    assert np.array_equal(x.week_slot, (x.index.day_of_week*24 + x.index.hour)//h)


@pytest.mark.parametrize('h', [1, 4])
def test_independent_timestamp_lookup(h):
    # 独立按时间戳查原表，避免把生成代码的行号偏移错误复制进测试。
    x, y = read(h)
    raw = inputs(h).set_index('start').orders
    def lookup(hours):
        source = x.index - pd.Timedelta(hours=hours)
        assert (source + pd.Timedelta(hours=h) <= y.as_of).all()
        return raw.loc[source].to_numpy()

    known = x.index.hour < 16
    assert np.array_equal(known, x.lag24_known)
    times = x.index - pd.to_timedelta(np.where(known, 24, 168), unit='h')
    assert (times + pd.Timedelta(hours=h) <= y.as_of).all()
    assert np.array_equal(raw.loc[times], x.lag24_safe)
    for lag in [48, 168, 336]:
        assert np.array_equal(lookup(lag), x[f'lag{lag}'])
    weeks = np.column_stack([lookup(168*k) for k in range(1,9)])
    for k in [4, 8]:
        for name, func in [('mean',np.mean),('median',np.median),('range',np.ptp)]:
            np.testing.assert_allclose(x[f'same_{k}w_{name}'], func(weeks[:,:k],axis=1))
    # 将原始记录标到结束时刻，随后按截点对齐右闭滚动窗。
    raw.index += pd.Timedelta(hours=h)
    for k in [7,28]:
        window = raw.rolling(f'{k}D')
        for key, series in [('mean',window.mean()), ('max',window.max()),
                            ('std',window.std(ddof=0)), ('zero',raw.eq(0).rolling(f'{k}D').mean())]:
            np.testing.assert_allclose(x[f'roll_{k}d_{key}'], series.loc[y.as_of], atol=1e-10)
    np.testing.assert_allclose(x.trend_gap, x.roll_7d_mean-x.roll_28d_mean, atol=1e-12)


def test_weights():
    w = pd.read_csv(DEST/'shares_4h.csv', index_col='start', parse_dates=['start'])
    assert w.index.equals(read(4)[0].index) and (w.values > 0).all()
    np.testing.assert_allclose(w.sum(axis=1), 1)
    raw = inputs(1).set_index('start').orders
    counts = sum(raw.loc[read(1)[0].index - pd.Timedelta(weeks=k)].values for k in range(1,9))
    counts = counts.reshape(-1,4)
    np.testing.assert_allclose(w, (counts+1)/(counts.sum(axis=1,keepdims=True)+4))


@pytest.mark.parametrize('h', [1, 4])
def test_future_mutation(h):
    x, y = read(h)
    raw = inputs(h)
    weights = pd.read_csv(DEST/'shares_4h.csv', index_col='start', parse_dates=['start'])
    # 逐日将截点开始的未知订单替换为极端值，每次只重算该目标日。
    for day, group in y.groupby(y.index.normalize()):
        cutoff = group.as_of.iloc[0]
        altered = raw.loc[raw.start < day + pd.Timedelta(days=1)].copy()
        altered['warmup'] = altered.start < day
        altered.loc[altered.end > cutoff, 'orders'] += 100000
        actual, labels, _, ratios = build(altered, h)
        assert (labels.orders >= 100000).all()
        np.testing.assert_allclose(actual, x.loc[group.index], atol=1e-12, rtol=1e-12)
        if h == 1:
            np.testing.assert_allclose(ratios[0], weights.loc[group.index[::4]], atol=1e-12)


@pytest.mark.parametrize('h', [1, 4])
def test_label_cutoff(h):
    _, y = read(h)
    for split, allowed in [('validation',['train']), ('test',['train','validation'])]:
        cutoff = y.loc[y.split.eq(split),'as_of'].min()
        mask = fit_rows(y, cutoff, allowed)
        assert y.loc[mask].end.max() == cutoff
        assert y.split.isin(allowed).sum()-mask.sum() == 8//h
        assert not (mask & y.split.eq(split)).any()
