"""核对回放、因果边界与 2.2 的独立实现。"""
import pandas as pd
import numpy as np
import pytest
from src.baselines import (ROOT, FIRST, END, DAYS, MODELS, COLS, load, predict,
                           replay, convert, metrics, OUT)


@pytest.mark.parametrize('h', [1,4])
def test_replay(h):
    s = load(h)
    df = replay(s,h)
    assert len(df)==61*24//h and df.actual.sum()==13812
    assert df.index.min()==FIRST and df.index.max()+pd.Timedelta(hours=h)==END
    assert (df.as_of == df.index.normalize()-pd.Timedelta(hours=8)).all()
    assert (df.latest_source_end <= df.as_of).all()
    # 与上一阶段特征表交叉验证，包含所有模型、日期及窗口。
    x = pd.read_csv(ROOT/f'data/features/X_{h}h.csv',index_col='start',
                    parse_dates=['start'],usecols=['start']+COLS,nrows=428*24//h)
    np.testing.assert_allclose(df[MODELS], x.loc[df.index,COLS])
    if h==1:
        w = pd.read_csv(ROOT/'data/features/shares_4h.csv',index_col='start',
                        parse_dates=['start'],nrows=428*6)
        np.testing.assert_allclose(df.weight.values.reshape(-1,4), w.loc[df.index[::4]])
    stored = pd.read_csv(OUT/f'predictions_{h}h.csv',index_col='start',
                         parse_dates=['start','as_of','latest_source_end'])
    pd.testing.assert_frame_equal(stored,df,check_freq=False,check_dtype=False)


@pytest.mark.parametrize('h', [1,4])
def test_mutation(h):
    s = load(h)
    for day in DAYS:
        cutoff = day-pd.Timedelta(hours=8)
        original = predict(s,day,h)
        altered = s.copy()
        # 让当前截点及以后的所有箱暴增，包含目标日和之后各日。
        altered.loc[cutoff:] += 100000
        assert altered.loc[day] != s.loc[day]
        pd.testing.assert_frame_equal(original,predict(altered,day,h))
        # 再以物理删除未来的输入重放
        pd.testing.assert_frame_equal(original,predict(s[s.index<cutoff],day,h))


def test_routes():
    a,b = (replay(load(h),h) for h in [1,4])
    r = convert(a,b)
    assert np.allclose(a.weight.values.reshape(-1,4).sum(1),1)
    # 均值与加总可交换，中位数不保证可交换。
    np.testing.assert_allclose(r['小时预测求和'][MODELS[:3]],b[MODELS[:3]])
    assert not np.array_equal(r['小时预测求和'].M3,b.M3)
    b.actual = b.actual+999
    a.actual = a.actual+999/4
    for key, frame in convert(a,b).items():
        pd.testing.assert_frame_equal(frame,r[key])


def test_score():
    m = metrics(pd.Series([0,10,20]),pd.Series([4,10,14]),15)
    assert m['MAE']==pytest.approx(10/3) and m['WAPE']==pytest.approx(100/3)
    assert m['Bias']==pytest.approx(-200/30) and m['峰时欠预测率']==30
    assert m['RMSE']==pytest.approx(np.sqrt(52/3))
    assert np.isnan(metrics(pd.Series([0]),pd.Series([1]),15)['WAPE'])
