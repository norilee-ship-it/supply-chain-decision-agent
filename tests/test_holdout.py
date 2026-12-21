"""阶段 2.6 回归检查。先执行预测和评分模块。"""
import pytest
from src.holdout import *
from src.holdout_scores import load
from src.features import DEST


@pytest.mark.parametrize('h',[1,4])
def test_full_grid(h):
    verify()
    x,meta,y,w=build_inputs(h)
    old=load(DEST/f'X_{h}h.csv')
    assert old.index.equals(x.index) and old.columns.equals(x.columns)
    np.testing.assert_allclose(x,old,atol=1e-12)
    out=load(OUT/f'pred_{h}h.csv')
    audit=pd.read_csv(OUT/'audit.csv',parse_dates=['day','as_of','latest_label_end'])
    logs=audit[audit.h==h]
    assert logs.day.tolist()==list(DAYS)
    assert len(out)==2136//h and out.index.equals(x.index[x.index>=DAYS[0]])
    assert (logs.as_of==logs.latest_label_end).all()
    assert (logs.day-logs.as_of==pd.Timedelta(hours=8)).all()
    assert logs.n_train.tolist()==[(10264+i*24)//h for i in range(89)]
    assert np.array_equal(out.as_of.astype('datetime64[us]'),meta.loc[out.index,'as_of'])
    assert np.allclose(out[R],np.sort(out[Q],axis=1))
    # 独立用时间索引复算基准和权重，核对每一个预测窗口。
    weekly=np.column_stack([y.loc[out.index-pd.Timedelta(weeks=k)] for k in range(1,9)])
    np.testing.assert_allclose(out.M0,weekly[:,0])
    np.testing.assert_allclose(out.M2,weekly.mean(1))
    if h==1:
        counts=weekly.sum(1).reshape(-1,4)+1
        np.testing.assert_allclose(np.vstack(w),counts/counts.sum(1,keepdims=True))


@pytest.mark.parametrize('h',[1,4])
def test_hidden_future(h):
    x,meta,y,_=build_inputs(h)
    saved=load(OUT/f'pred_{h}h.csv')
    raw=inputs(h)
    for day in pd.to_datetime(['2018-06-01','2018-07-01','2018-08-28']):
        t=day-pd.Timedelta(hours=8)
        # 真实可见前缀重算目标特征。随后扰动所有未知标签及无关未来输入。
        visible=raw.loc[raw.end<=t,'orders'].values
        rebuilt,_=snapshot(visible,h,day.weekday(),day.month)
        np.testing.assert_allclose(rebuilt,x[meta.as_of==t])
        fake=y.copy()
        fake.loc[meta.end>t]+=100000
        other=x.copy()
        other.loc[(meta.end>t)&(meta.as_of!=t)]=0
        pred,_=train_day(other,meta,fake,day,h)
        np.testing.assert_allclose(pred[POINT+Q+R],saved.loc[pred.index,POINT+Q+R],atol=1e-7)


def test_handoff():
    feed=load(FEED/'demand_hourly.csv')
    assert list(feed)==['end','as_of','block_start','block_M6','weight',*C['staffing_scenarios'],'version']
    assert len(feed)==2136 and feed.index.is_unique and feed.index.is_monotonic_increasing
    assert (pd.to_datetime(feed.as_of)==feed.index.normalize()-pd.Timedelta(hours=8)).all()
    assert (pd.to_datetime(feed.end)==feed.index+pd.Timedelta(hours=1)).all()
    assert (pd.to_datetime(feed.block_start)==feed.index.floor('4h')).all()
    assert (feed[C['staffing_scenarios']]>=0).all().all()
    np.testing.assert_allclose(feed.primary,feed.block_M6*feed.weight)
    np.testing.assert_allclose(feed.weight.resample('4h').sum(),1)
    np.testing.assert_allclose(feed.primary.resample('4h').sum(),load(OUT/'pred_4h.csv').M6)
    assert (feed.groupby('as_of').size()==24).all()
    for line in (OUT/'forecast.sha256').read_text().splitlines():
        sha,name=line.split()
        file=(FEED if name.startswith('demand') else OUT)/name
        assert hashlib.sha256(file.read_bytes()).hexdigest()==sha


def test_scoring():
    scores=pd.read_csv(OUT/'scores.csv')
    for route,h,key in [('allocated',1,'allocated'),('direct_1h',1,'pred_1h'),('direct_4h',4,'pred_4h')]:
        actual=load(OUT/f'actual_{h}h.csv').actual
        pred=load(OUT/f'{key}.csv')
        assert actual.sum()==18952
        for row in scores[(scores.route==route)&(scores.period=='全期')].itertuples():
            e=pred[row.model].values-actual.values
            assert row.WAPE==pytest.approx(100*np.abs(e).sum()/18952)
            assert row.Bias==pytest.approx(100*e.sum()/18952)

