"""运行 python -m pytest -q tests/test_ml.py。只依赖截至 2018-05-31 的数据。"""
import pytest
from threadpoolctl import threadpool_limits
from src.ml import read, fold, b, pd, np, OUT, NAMES
from src.ml_scores import read_predictions, ALL
from src.features import snapshot, shares


@pytest.mark.parametrize('h',[1,4])
def test_features_from_prefix(h):
    # 校验全部训练与验证输入。只把真实的历史前缀交给特征函数。
    x,y=read(h)
    raw=b.load(h)
    preds=read_predictions(h)
    for day in x.index[::24//h]:
        t=day-pd.Timedelta(hours=8)
        end=int((t-b.BEGIN)/pd.Timedelta(hours=h))
        hist=raw.values[:end]
        assert raw.index[end-1]+pd.Timedelta(hours=h)==t
        rebuilt,_=snapshot(hist,h,day.weekday(),day.month)
        idx=pd.date_range(day,periods=24//h,freq=f'{h}h')
        assert rebuilt.columns.equals(x.columns)
        np.testing.assert_allclose(x.loc[idx],rebuilt,atol=1e-12)
        if h==1 and day>=b.FIRST:
            np.testing.assert_allclose(preds.loc[idx,'weight'],shares(hist).ravel())


@pytest.mark.parametrize('h',[1,4])
def test_cutoff(h):
    x,y=read(h)
    detail=read_predictions(h)
    log=pd.read_csv(OUT/'audit.csv',parse_dates=['day','as_of','latest_end'])
    log=log[log.h==h]
    assert np.array_equal(log.day,b.DAYS)
    assert np.array_equal(detail.index,x.index[x.index>=b.FIRST])
    assert (detail[NAMES]>=0).all().all() and np.isfinite(detail[NAMES]).all().all()
    for r in log.itertuples():
        assert r.latest_end==r.as_of==r.day-pd.Timedelta(hours=8)
        assert (y.end<=r.as_of).sum()==r.n_train
        assert ((y.end<=r.as_of)&(y.split=='validation')).sum()==r.n_validation_seen
    assert log.iloc[0].n_train==8800//h and detail.actual.sum()==13812


@pytest.mark.parametrize('h',[1,4])
def test_refit_with_future_corrupted(h):
    # 首日、月界与末日重训五个模型。改动未知标签和无关的未来输入，
    # 保留目标日已通过历史前缀校验的合法特征，比较磁盘中的原始预测。
    x,y=read(h)
    old=read_predictions(h)
    for day in pd.to_datetime(['2018-04-01','2018-05-01','2018-05-31']):
        t=day-pd.Timedelta(hours=8)
        labels=y.copy()
        labels.loc[y.end>t,'orders']+=100000
        changed=x.copy()
        changed.loc[(y.end>t)&(y.as_of!=t),:]=0
        with threadpool_limits(limits=1):
            new,_,_=fold(changed,labels,day,h)
        np.testing.assert_allclose(old.loc[new.index,NAMES],new,atol=1e-7,rtol=1e-7)


def test_scores():
    scores=pd.read_csv(OUT/'scores.csv')
    base=pd.read_csv(b.OUT/'scores.csv')
    keys=['路线','模型','分组']
    for key in ['MAE','RMSE','WAPE','Bias','峰时欠预测率']:
        now=scores[scores.模型.isin(b.MODELS)].set_index(keys)[key]
        np.testing.assert_allclose(now,base.set_index(keys).loc[now.index,key],atol=1e-10)
    q=pd.read_csv(OUT/'risk.csv')
    for h,route in [(1,'小时直预测'),(4,'四小时直预测')]:
        raw=read_predictions(h)
        err=raw.actual-raw.M8
        row=q[(q.路线==route)&(q.模型=='M8')&(q.分组=='全期')].iloc[0]
        assert row.Pinball80==pytest.approx(np.maximum(.8*err,-.2*err).mean())
        assert row.覆盖率==pytest.approx(100*(err<=0).mean())
    hourly=pd.read_csv(OUT/'allocated_1h.csv',index_col='start',parse_dates=['start'])
    np.testing.assert_allclose(hourly.resample('4h').sum(),read_predictions(4)[ALL])
