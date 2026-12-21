"""阶段 2.6：严格按冻结协议出预测，不在本模块计算测试分数。"""
from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from joblib import Parallel, delayed, parallel_config
from src.features import inputs, snapshot, shares, BEGIN

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/holdout'
FEED=ROOT/'data/staffing'
CFG=ROOT/'configs/holdout_v1.json'
C=json.loads(CFG.read_text(encoding='utf8'))
ID=hashlib.sha256(CFG.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
DAYS=pd.date_range(C['start'],C['stop_exclusive'],inclusive='left')
Q=[f'Q{i}' for i in C['quantiles']]
R=[f'R{i}' for i in C['quantiles']]
POINT=['M0','M2','M5','M6','slim','Q50']


def verify():
    for file,digest in C['files'].items():
        assert hashlib.sha256((ROOT/file).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==digest,file
    assert ID==(CFG.with_suffix('.sha256')).read_text().strip()


def build_inputs(h):
    # 从下单序列逐日截取历史，目标特征在每个日期只能看到它自己的前一日16时。
    df=inputs(h)
    series=df.set_index('start').orders
    meta=df.loc[~df.warmup,['start','end','as_of']].set_index('start')
    parts,weights=[],[]
    for day in meta.index[::24//h]:
        t=day-pd.Timedelta(hours=8)
        n=(t-BEGIN)//pd.Timedelta(hours=h)
        assert df.end.iat[n-1]==t
        past=series.values[:n]
        day_x,_=snapshot(past,h,day.weekday(),day.month)
        parts.append(day_x)
        if h==1 and day>=DAYS[0]:
            weights.append(shares(past))
    x=pd.concat(parts,ignore_index=True)
    x.index=meta.index
    assert list(x)==C['features'] and np.isfinite(x.values).all()
    return x,meta,series.loc[x.index],weights


def train_day(x,meta,y,day,h):
    # 测试集允许滚动更新，但尚未完整结束的标签不能参加拟合。
    cutoff=day-pd.Timedelta(hours=8)
    known=meta.end<=cutoff
    idx=pd.date_range(day,periods=24//h,freq=f'{h}h',name='start')
    train=x.loc[known]
    labels=y.loc[train.index]
    target=x.loc[idx]
    assert meta.loc[known,'end'].max()==cutoff and (meta.loc[idx,'as_of']==cutoff).all()
    assert not train.index.intersection(idx).size
    p=pd.DataFrame(index=idx)
    for key in ['M0','M2']:
        p[key]=target[C[key]]
    # 每个预测日都从零重训固定模型，不能对次日标签做早停或动态选参。
    models={'M5':RandomForestRegressor(**C['M5'])}
    for m in ['M6','slim']:
        models[m]=LGBMRegressor(objective=C['M6'],**C['lightgbm'])
    for q in C['quantiles']:
        models[f'Q{q}']=LGBMRegressor(objective='quantile',alpha=q/100,**C['lightgbm'])
    for key,model in models.items():
        cols=[c for c in x if key!='slim' or not c.startswith('same_')]
        model.fit(train[cols],labels)
        p[key]=np.maximum(0,model.predict(target[cols]))
    # 同一时刻的独立分位预测可能交叉，排序修正，不使用事后真值。
    p[R]=np.sort(p[Q].values,axis=1)
    assert np.isfinite(p.values).all() and (p.values>=0).all()
    p['as_of']=cutoff
    log=dict(h=h,day=day,as_of=cutoff,latest_label_end=meta.loc[known,'end'].max(),
             n_train=len(train),prior_test_labels=int((train.index>=DAYS[0]).sum()),n_pred=len(idx))
    return p,log


def allocate(four,w):
    # 按块内历史比例拆分点预测，不能把真实块总量或真实小时比例传入。
    assert w.shape==(len(four),4) and (w>0).all()
    np.testing.assert_allclose(w.sum(axis=1),1)
    matrix=np.repeat(four[POINT].values,4,axis=0)*w.ravel()[:,None]
    idx=pd.date_range(DAYS[0],periods=len(matrix),freq='h',name='start')
    result=pd.DataFrame(matrix,index=idx,columns=POINT)
    np.testing.assert_allclose(result.resample('4h').sum(),four[POINT])
    result['weight']=w.ravel()
    return result


def staffing(one,four,alloc):
    # 主方案和风险情景是可替换的输入，绝不能叠加。保留连续期望值。
    f=pd.DataFrame(index=one.index)
    f['end']=f.index+pd.Timedelta(hours=1)
    f['as_of']=one.as_of
    f['block_start']=f.index.floor('4h')
    f['block_M6']=np.repeat(four.M6.values,4)
    f['weight']=alloc.weight
    f['primary']=alloc.M6
    for key in ['M6','Q50','R70','R80','R90']:
        f['direct_'+key]=one[key]
    f['version']=C['version']
    assert f.index.is_unique and not f.isna().any().any()
    return f


def main():
    verify()
    OUT.mkdir(exist_ok=True,parents=True)
    FEED.mkdir(exist_ok=True,parents=True)
    predictions,logs={},[]
    for h in C['horizons']:
        x,meta,y,w=build_inputs(h)
        if h==1:
            weights=np.vstack(w)
        with parallel_config(backend='loky',inner_max_num_threads=1):
            results=Parallel(n_jobs=6,verbose=5)(delayed(train_day)(x,meta,y,d,h) for d in DAYS)
        predictions[h]=pd.concat([v[0] for v in results])
        logs.extend(row[1] for row in results)
        predictions[h].to_csv(OUT/f'pred_{h}h.csv')
    one,four=predictions[1],predictions[4]
    a=allocate(four,weights)
    a.to_csv(OUT/'allocated.csv')
    staffing(one,four,a).to_csv(FEED/'demand_hourly.csv')
    pd.DataFrame(logs).to_csv(OUT/'audit.csv',index=False)
    print('Forecasts sealed',ID)


if __name__=='__main__':
    main()

