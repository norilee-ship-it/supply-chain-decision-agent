"""2.6 评分独立运行。真实订单存放在评估目录，禁止传给排班求解器。"""
from src.holdout import OUT,FEED,POINT,C,ID,Q,R,DAYS,ROOT,inputs,verify,pd,np,hashlib
from src.baselines import metrics


def load(file):
    return pd.read_csv(file,index_col='start',parse_dates=['start'])


def score():
    verify()
    names=[OUT/'pred_1h.csv',OUT/'pred_4h.csv',OUT/'allocated.csv',FEED/'demand_hourly.csv']
    # 记录预测文件摘要，以便事后确认评分时使用的是同一批预测。
    (OUT/'forecast.sha256').write_text(''.join(
        f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in names),encoding='utf8')
    a,b,split,feed=map(load,names)
    truth={}
    for h in (1,4):
        f=inputs(h)
        assert f.loc[f.split=='train','orders'].quantile(.9)==C['threshold_gt'][str(h)]
        truth[h]=f.loc[f.split=='test'].set_index('start').orders
        truth[h].rename('actual').to_csv(OUT/f'actual_{h}h.csv')
    assert truth[1].sum()==18952 and truth[1].resample('4h').sum().equals(truth[4])
    np.testing.assert_allclose(feed.primary,split.M6)
    np.testing.assert_allclose(feed.primary.resample('4h').sum(),b.M6)
    scores,quant,daily,paired=[],[],[],[]
    for route,h,p in [('direct_1h',1,a),('direct_4h',4,b),('allocated',1,split)]:
        y=truth[h]
        assert p.index.equals(y.index)
        limits=C['threshold_gt'][str(h)]
        months=y.index.month
        masks={'全期':months>0,'六月':months==6,'七月':months==7,'八月1–28日':months==8,
               '工作日':y.index.day_of_week<5,'周末':y.index.day_of_week>=5}
        masks.update({f'{i:02}时段':y.index.hour//4==i//4 for i in range(0,24,4)})
        for m in POINT:
            for period,mask in masks.items():
                scores.append(dict(route=route,model=m,period=period,**metrics(y[mask],p.loc[mask,m],limits)))
            frame=pd.DataFrame(dict(actual=y,pred=p[m],absolute=(p[m]-y).abs())).resample('D').sum()
            frame['WAPE']=100*frame.absolute/frame.actual.replace(0,np.nan)
            daily.append(frame.assign(route=route,model=m).reset_index())
        if route!='allocated':
            for period,mask in list(masks.items())[:4]:
                for m in Q+R:
                    err=y[mask]-p.loc[mask,m]
                    frac=int(m[1:])/100
                    quant.append(dict(route=route,model=m,period=period,coverage=100*(err<=0).mean(),
                        pinball=np.maximum(frac*err,(frac-1)*err).mean(),short=err.clip(lower=0).sum(),
                        excess=(-err).clip(lower=0).sum(),**metrics(y[mask],p.loc[mask,m],limits)))
    # 使用相同的日期索引为各路线配对，连续七天为一块。
    n=len(DAYS)
    draws=(np.random.default_rng(26).integers(n,size=(5000,(n+6)//7,1))+np.arange(7)).reshape(5000,-1)[:,:n]%n
    y=truth[1]
    for label,ref in [('direct_M2',a.M2),('direct_M6',a.M6),('allocated_M0',split.M0)]:
        diff=((feed.primary-y).abs()-(ref-y).abs()).resample('D').sum().values
        denom=y.resample('D').sum().values
        sim=100*diff[draws].sum(axis=1)/denom[draws].sum(axis=1)
        paired.append(dict(reference=label,delta=100*diff.sum()/denom.sum(),
                           low=np.quantile(sim,.025),high=np.quantile(sim,.975),
                           wins=(diff<0).sum(),ties=(diff==0).sum(),losses=(diff>0).sum()))
    # 所有路线共用原始订单，分组指标按订单数加权，而非对日百分比做算术平均。
    for name,frame in [('scores',pd.DataFrame(scores)),('quantiles',pd.DataFrame(quant)),
                       ('daily',pd.concat(daily)),('paired',pd.DataFrame(paired))]:
        frame.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(ID)


if __name__=='__main__':
    score()

