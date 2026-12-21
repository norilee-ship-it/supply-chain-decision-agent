"""阶段 2.4。项目根目录运行 python -m src.ml。"""
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from src import baselines as b
from src.features import DEST, fit_rows

OUT = b.ROOT/'reports/ml'
NAMES = ['M4','M5','M6','M7','M8']
Q = .80  # 事前指定高分位，低估一单的损失是高估的四倍
START = pd.Timestamp('2017-03-30')


def read(h):
    # 仅加载首个预热完成日到验证末日。严格按白名单读列，标签单独存储。
    idx = pd.date_range(START, b.END, freq=f'{h}h', inclusive='left')
    fields = json.loads((DEST/'feature_names.json').read_text())
    assert len(set(fields)) == 29 and not set(fields).intersection(
        {'orders','split','end','start','as_of','actual','approvals'})
    x = pd.read_csv(DEST/f'X_{h}h.csv', index_col='start', parse_dates=['start'],
                    usecols=['start']+fields, nrows=len(idx))[fields]
    y = pd.read_csv(DEST/f'labels_{h}h.csv', index_col='start',
                    parse_dates=['start','as_of','end'], nrows=len(idx))
    assert x.index.equals(idx) and y.index.equals(idx) and np.isfinite(x.values).all()
    assert (y.end == idx + pd.Timedelta(hours=h)).all()
    assert (y.as_of == idx.normalize() - pd.Timedelta(hours=8)).all()
    assert np.array_equal(y.split, np.where(idx<b.FIRST,'train','validation'))
    assert np.array_equal(y.orders, b.load(h).loc[idx])
    return x,y


def models():
    # Ridge 的编码字典、均值、方差都在当次训练子集上拟合。
    cat = ['hour','weekday','month','week_slot']
    prep = ColumnTransformer([('calendar',OneHotEncoder(handle_unknown='ignore'),cat)],
                             remainder=StandardScaler())
    common = dict(n_estimators=100, learning_rate=.05, num_leaves=15, min_child_samples=40,
                  reg_lambda=2., random_state=24, n_jobs=1, verbosity=-1,
                  deterministic=True, force_col_wise=True, importance_type='gain')
    return {
        'M4':make_pipeline(prep,Ridge(alpha=10, solver='lsqr',tol=1e-6)),
        'M5':RandomForestRegressor(n_estimators=60, max_depth=12, min_samples_leaf=8,
                                   max_features=.7,random_state=24,n_jobs=1),
        'M6':LGBMRegressor(objective='regression',**common),
        'M7':LGBMRegressor(objective='poisson',**common),
        'M8':LGBMRegressor(objective='quantile',alpha=Q,**common)
    }


def fold(x,y,day,h):
    # 扩展窗口在线更新：前面验证日已经结束的箱可以进入训练，未知标签始终排除。
    t = day - pd.Timedelta(hours=8)
    seen = fit_rows(y,t,('train','validation'))
    target = pd.date_range(day, periods=24//h, freq=f'{h}h',name='start')
    train, labels, future = x.loc[seen], y.loc[seen,'orders'], x.loc[target]
    latest = y.loc[seen,'end'].max()
    assert latest == t and (y.loc[target,'as_of']==t).all()
    assert train.index.intersection(target).empty and len(train)==(t-START)//pd.Timedelta(hours=h)
    pred = pd.DataFrame(index=target)
    gains = []
    for name, model in models().items():
        # 每天从头训练，不传验证标签，不通过回测期早停或选参。
        model.fit(train,labels)
        pred[name] = np.maximum(0,model.predict(future))
        if name in ['M6','M7','M8']:
            g = model.feature_importances_
            gains.append(dict(h=h, day=day, model=name, **dict(zip(x.columns,g/g.sum()))))
    assert np.isfinite(pred.values).all()
    return pred, dict(h=h,day=day,as_of=t,latest_end=latest,n_train=len(train),
                      n_validation_seen=int((y.loc[seen,'split']=='validation').sum())), gains


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    audit, gains = [], []
    for h in [1,4]:
        x,y = read(h)
        # 各日独立并行，限制每个进程的底层线程，避免过度占用资源。
        with parallel_config(backend='loky',inner_max_num_threads=1):
            results = Parallel(n_jobs=5, verbose=5)(delayed(fold)(x,y,day,h) for day in b.DAYS)
        preds = pd.concat([r[0] for r in results])
        for _,a,g in results:
            audit.append(a)
            gains.extend(g)
        # 到这里预测已经冻结，才合并旧基准、实际量和历史拆分权重。
        base = pd.read_csv(b.OUT/f'predictions_{h}h.csv',index_col='start',
                           parse_dates=['start','as_of'])
        assert base.index.equals(preds.index)
        assert np.array_equal(y.loc[base.index,'orders'],base.actual)
        assert (y.loc[base.index,'as_of']==base.as_of).all()
        np.testing.assert_allclose(x.loc[base.index,b.COLS],base[b.MODELS])
        base.join(preds).to_csv(OUT/f'predictions_{h}h.csv')
    pd.DataFrame(audit).to_csv(OUT/'audit.csv',index=False)
    pd.DataFrame(gains).to_csv(OUT/'gain_daily.csv',index=False)


if __name__=='__main__':
    run()
