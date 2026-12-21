"""从已冻结的逐窗预测评分。运行 python -m src.ml_scores。"""
from src.ml import OUT, Q, b, np, pd, NAMES

ALL = b.MODELS + NAMES


def read_predictions(h):
    return pd.read_csv(OUT/f'predictions_{h}h.csv',index_col='start',parse_dates=['start','as_of'])


def evaluate():
    a,c = map(read_predictions,[1,4])
    assert np.array_equal(a.actual.resample('4h').sum(),c.actual)
    hourly = np.repeat(c[ALL].values,4,axis=0)
    # 仅用事前历史权重拆分预测量。Q80 拆分后的各小时值不保证仍是逐小时 Q80。
    split = pd.DataFrame(hourly*a.weight.values[:,None],index=a.index,columns=ALL)
    np.testing.assert_allclose(split.resample('4h').sum(),c[ALL])
    split.to_csv(OUT/'allocated_1h.csv')
    routes = {'小时直预测':a[ALL],'四小时直预测':c[ALL],'四小时按历史拆分':split}
    limits = {h:s[s.index<b.FIRST].quantile(.90) for h,s in [(1,b.load(1)),(4,b.load(4))]}
    assert limits=={1:15,4:56}
    scores,daily = b.evaluate(routes,{1:a.actual,4:c.actual},limits)
    extra=[]
    for route,df in routes.items():
        y = c.actual if len(df)==len(c) else a.actual
        for label,mask in [('全期',y.index>=b.FIRST),('4月',y.index.month==4),
                           ('5月',y.index.month==5),('末9天',y.index>='2018-05-23')]:
            for name,p in df.items():
                # 分位损失对低估与高估分别赋予 0.8 和 0.2 的权重；零单也可评分。
                err = y[mask]-p[mask]
                miss,over = err.clip(lower=0),(-err).clip(lower=0)
                extra.append([route,name,label,(Q*miss+(1-Q)*over).mean(),
                              100*(err<=0).mean(),miss.sum(),over.sum(),y[mask].sum(),p[mask].sum()])
    risk=pd.DataFrame(extra,columns='路线 模型 分组 Pinball80 覆盖率 欠估量 超估量 实际 预测'.split())
    # 每次重抽取相同日期配对比较，避免把相邻小时当成独立样本。
    rng=np.random.default_rng(24)
    n=len(b.DAYS)
    ix=(rng.integers(n,size=(5000,9,1))+np.arange(7)).reshape(5000,-1)[:,:n]%n
    pairs=[]
    for route,g in daily.groupby('路线'):
        x=g.pivot(index='日期',columns='模型',values='绝对误差')
        y=g[g.模型=='M0'].set_index('日期').loc[x.index,'实际'].values
        ref='M2' if route=='小时直预测' else 'M0'
        for name in NAMES:
            diff=(x[name]-x[ref]).values
            delta=100*diff[ix].sum(1)/y[ix].sum(1)
            pairs.append([route,name,ref,100*diff.sum()/y.sum(),*np.quantile(delta,[.025,.975]),
                          (diff<0).sum(),(diff==0).sum(),(diff>0).sum()])
    paired=pd.DataFrame(pairs,columns='路线 模型 参照 差值 下界 上界 胜 平 负'.split())
    gain=pd.read_csv(OUT/'gain_daily.csv').drop(columns='day').groupby(['h','model']).mean().T
    gain.columns=[f'{h}h_{model}' for h,model in gain.columns]
    gain.to_csv(OUT/'gain.csv',encoding='utf-8-sig')
    for filename,frame in [('scores',scores),('daily',daily),('risk',risk),('paired',paired)]:
        frame.to_csv(OUT/f'{filename}.csv',index=False,encoding='utf-8-sig')
    print(scores[scores.分组=='全期'].round(3).to_string(index=False))


if __name__=='__main__':
    evaluate()
