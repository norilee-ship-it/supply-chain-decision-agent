"""阶段 2.5 的时间边界、解释守恒和未来扰动测试。"""
import pytest
from src.optimize import read,OUT,CUT,ORIGINS,inner,groups,fold,json,b,pd,np
from src.opt_scores import frames
from src.opt_reference import reference
from src.features import snapshot


def ref(h,name):
    return pd.read_csv(OUT/f'{name}_{h}h.csv',index_col='start',parse_dates=['start'])


@pytest.mark.parametrize('h',[1,4])
def test_inner(h):
    x,y=read(h)
    perturbed=y.copy()
    perturbed.loc[y.end>CUT,'orders']+=100000
    xx=x.copy()
    xx.loc[y.end>CUT]=0
    for day,original,changed in zip(ORIGINS,inner(x,y),inner(xx,perturbed)):
        a,labels,v,truth=original
        assert a.index.max()+pd.Timedelta(hours=h)==day-pd.Timedelta(hours=8)
        assert truth.index.max()+pd.Timedelta(hours=h)<=CUT
        assert len(v)==14*24//h and truth.index.min()==day
        for first,second in zip(original,changed):
            assert first.equals(second)
    trials=frames(h)[2]
    assert len(trials)==30 and trials.state.eq('COMPLETE').all()
    best=json.loads((OUT/f'best_{h}h.json').read_text())
    for name,val in best.items():
        assert trials.loc[trials.value.idxmin(),'params_'+name]==pytest.approx(val)


@pytest.mark.parametrize('h',[1,4])
def test_history(h):
    x,y=read(h)
    raw=b.load(h)
    assert [len(v) for v in groups(x).values()]==[9,5,6,9]
    # 物理截断，再独立重新计算每一天的特征，覆盖训练与验证样本。
    for day in x.index[::24//h]:
        t=day-pd.Timedelta(hours=8)
        end=int((t-b.BEGIN)/pd.Timedelta(hours=h))
        expected,_=snapshot(raw.values[:end],h,day.weekday(),day.month)
        assert expected.columns.equals(x.columns)
        np.testing.assert_allclose(expected,x.loc[y.as_of==t],atol=1e-12)
    audit=pd.read_csv(OUT/f'audit_{h}h.csv',parse_dates=['as_of','end','day'])
    assert audit.day.tolist()==list(b.DAYS)
    assert (audit.end==audit.as_of).all()
    assert (audit.day-audit.as_of==pd.Timedelta(hours=8)).all()
    assert np.array_equal(audit.rows,[sum(y.end<=t) for t in audit.as_of])


@pytest.mark.parametrize('h',[1,4])
def test_outputs(h):
    p,sh,_=frames(h)
    assert len(p)==61*24//h and p.actual.sum()==13812 and p.index.max()<b.END
    for sv,col in [(sh,'opt'),(ref(h,'ref_shap'),'M6')]:
        assert sv.index.equals(p.index)
        np.testing.assert_allclose(sv.drop(columns='raw').sum(axis=1),sv.raw,atol=1e-8)
        np.testing.assert_allclose(sv.raw.clip(lower=0),p[col],atol=1e-8)
    np.testing.assert_allclose(p.Q80,p.M8,atol=1e-8)
    np.testing.assert_allclose(np.sort(p[['Q50','Q70','Q80','Q90']],axis=1),p[['R50','R70','R80','R90']])
    risk=pd.read_csv(OUT/'quantiles.csv')
    for row in risk[(risk.h==h)&(risk.period=='全部')].itertuples():
        err=p.actual-p[row.model]
        assert row.coverage==pytest.approx(100*(err<=0).mean())
        assert row.pinball==pytest.approx((err*(int(row.model[1:])/100-(err<0).astype(int))).mean())


@pytest.mark.parametrize('h',[1,4])
def test_future(h):
    x,y=read(h)
    p,sh,_=frames(h)
    params=json.loads((OUT/f'best_{h}h.json').read_text())
    for day in pd.to_datetime(['2018-04-01','2018-05-01','2018-05-31']):
        t=day-pd.Timedelta(hours=8)
        fake=y.copy()
        fake.loc[y.end>t,'orders']+=100000
        inputs=x.copy()
        inputs.loc[(y.end>t)&(y.as_of!=t)]=0
        pred,contrib,_=fold(inputs,fake,day,params)
        base,phi=reference(inputs,fake,day)
        for test,stored in [(pred,p),(contrib,sh),(base,ref(h,'ref')),(phi,ref(h,'ref_shap'))]:
            np.testing.assert_allclose(test,stored.loc[test.index,test.columns],atol=1e-7)
