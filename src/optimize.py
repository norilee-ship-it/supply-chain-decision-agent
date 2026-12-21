"""阶段 2.5：先按训练期内部日期分折调参，再执行逐日回测。
在项目根目录运行 python -m src.optimize。依赖阶段 2.2 表和 2.4 预测。
"""
import json
import optuna
from joblib import Parallel, delayed, parallel_config
from lightgbm import LGBMRegressor
from src.ml import read, fit_rows, b, np, pd

OUT = b.ROOT/'reports/optimization'
CUT = b.FIRST-pd.Timedelta(hours=8)
ORIGINS = pd.to_datetime(['2017-11-15','2017-12-15','2018-01-15','2018-02-15','2018-03-15'])
QUANT = [50,70,80,90]
BASE = dict(num_leaves=15,n_estimators=100,learning_rate=.05,min_child_samples=40,
            reg_lambda=2.,colsample_bytree=1.)
GROUP = {'calendar':('hour','weekday','weekend','week_slot','month'),
         'lags':('lag',),'season':('same_',),'recent':('roll_','trend_gap')}


def groups(x):
    # 四组字段互斥。移除一组时保留其它组，所以测量的是有替代信息时的边际作用。
    result={name:[c for c in x if c.startswith(prefix)] for name,prefix in GROUP.items()}
    assert sorted(sum(result.values(),[]))==sorted(x.columns)
    return result


def model(params,q=None):
    loss = {'objective':'regression'} if q is None else {'objective':'quantile','alpha':q/100}
    return LGBMRegressor(**params,**loss,random_state=24,n_jobs=1,verbosity=-1,
                         deterministic=True,force_col_wise=True)


def inner(x,y):
    # 切断第一次外部预测时尚未产生的标签，包括 3 月 31 日 16 时以后的训练标签。
    ok=fit_rows(y,CUT)
    x,y=x.loc[ok],y.loc[ok]
    assert y.end.max()<=CUT and y.split.eq('train').all()
    folds=[]
    for start in ORIGINS:
        cutoff=start-pd.Timedelta(hours=8)
        train=y.end<=cutoff
        valid=(y.index>=start)&(y.index<start+pd.Timedelta(days=14))
        assert y.loc[train,'end'].max()==cutoff and y.loc[valid,'end'].max()<=CUT
        # 每折模型固定 14 天，但每一天的特征按其自身的历史截点更新。
        folds.append((x.loc[train],y.loc[train,'orders'],x.loc[valid],y.loc[valid,'orders']))
    return folds


def tune(h):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds=inner(*read(h))
    def objective(trial):
        params=dict(num_leaves=trial.suggest_int('num_leaves',7,31),
                    n_estimators=trial.suggest_int('n_estimators',60,180,step=20),
                    learning_rate=trial.suggest_float('learning_rate',.02,.10,log=True),
                    min_child_samples=trial.suggest_int('min_child_samples',20,120,step=10),
                    reg_lambda=trial.suggest_float('reg_lambda',.1,10.,log=True),
                    colsample_bytree=trial.suggest_float('colsample_bytree',.65,1.))
        error=volume=0
        for i,(train,label,target,truth) in enumerate(folds):
            pred=np.maximum(0,model(params).fit(train,label).predict(target))
            loss=np.abs(pred-truth).sum()
            trial.set_user_attr(f'fold{i+1}',100*loss/truth.sum())
            error+=loss
            volume+=truth.sum()
        return 100*error/volume
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=25))
    study.enqueue_trial(BASE)  # 第 0 组固定使用上一阶段 M6，便于比较。
    study.optimize(objective,n_trials=30,n_jobs=1)
    study.trials_dataframe().to_csv(OUT/f'trials_{h}h.csv',index=False)
    return study.best_params


def fold(x,y,day,params):
    t=day-pd.Timedelta(hours=8)
    seen=fit_rows(y,t,('train','validation'))
    target=y.as_of.eq(t)
    train,labels,xt=x.loc[seen],y.loc[seen,'orders'],x.loc[target]
    assert y.loc[seen,'end'].max()==t and xt.index.min()==day
    assert not (seen & target).any()
    p=pd.DataFrame(index=xt.index)
    # 完整优化模型的原生 TreeSHAP，最后一列为该折期望值。解释截零前的分数。
    fit=model(params).fit(train,labels)
    raw=fit.predict(xt)
    p['opt']=np.maximum(0,raw)
    shap=pd.DataFrame(fit.predict(xt,pred_contrib=True),index=xt.index,
                      columns=[*xt.columns,'base'])
    np.testing.assert_allclose(shap.sum(axis=1),raw,atol=1e-8)
    shap['raw']=raw
    # 逐组删除后重训，固定同粒度的最优参数，不用验证期再次搜索。
    for name,cols in groups(x).items():
        ab=model(params).fit(train.drop(columns=cols),labels)
        p['no_'+name]=np.maximum(0,ab.predict(xt.drop(columns=cols)))
    # 沿用 M8 结构，只改目标分位。Q80 是对上一阶段的独立复算。
    keys=[]
    for q in QUANT:
        k=f'Q{q}'
        keys.append(k)
        p[k]=np.maximum(0,model(BASE,q).fit(train,labels).predict(xt))
    # 独立训练时分位数可能交叉。排序只使用同一窗口的四个预测，不读实际量。
    p[['R'+str(q) for q in QUANT]]=np.sort(p[keys].values,axis=1)
    assert np.isfinite(p.values).all() and np.isfinite(shap.values).all()
    return p,shap,dict(day=day,as_of=t,end=y.loc[seen,'end'].max(),rows=len(train))


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        best=Parallel(n_jobs=2)(delayed(tune)(h) for h in (1,4))
        for h,params in zip((1,4),best):
            print(h,params,flush=True)
            (OUT/f'best_{h}h.json').write_text(json.dumps(params,indent=2),encoding='utf8')
            x,y=read(h)
            parts=Parallel(n_jobs=6,verbose=5)(delayed(fold)(x,y,day,params) for day in b.DAYS)
            p=pd.concat([v[0] for v in parts])
            # 到此才拼接旧模型和评估标签。
            prev=pd.read_csv(b.ROOT/f'reports/ml/predictions_{h}h.csv',
                             index_col='start',parse_dates=['start'])
            assert prev.index.equals(p.index) and np.array_equal(y.loc[p.index,'orders'],prev.actual)
            np.testing.assert_allclose(p.Q80,prev.M8,atol=1e-7)
            prev[['as_of','actual','M0','M2','M5','M6','M7','M8']].join(p).to_csv(OUT/f'pred_{h}h.csv')
            pd.concat([v[1] for v in parts]).to_csv(OUT/f'shap_{h}h.csv')
            pd.DataFrame([v[2] for v in parts]).to_csv(OUT/f'audit_{h}h.csv',index=False)


if __name__=='__main__':
    run()
