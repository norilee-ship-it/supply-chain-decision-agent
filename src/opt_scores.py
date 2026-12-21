"""汇总阶段 2.5 的样本外逐日预测与贡献，运行 python -m src.opt_scores。"""
from src.optimize import OUT,b,np,pd,QUANT,GROUP,read,groups


def frames(h):
    def get(name):
        return pd.read_csv(OUT/f'{name}_{h}h.csv',index_col='start',parse_dates=['start'])
    return get('pred'),get('shap'),pd.read_csv(OUT/f'trials_{h}h.csv')


def score():
    main,ab,quant,local,importance,checks,intervals=[],[],[],[],[],[],[]
    for h in (1,4):
        p,sh,trials=frames(h)
        x=read(h)[0].loc[p.index]
        features=sh[x.columns]
        for c in x:
            importance.append([h,c,features[c].abs().mean(),(features[c]>0).mean()])
        for group,cols in groups(x).items():
            # 先在每个样本内部合计有符号贡献，再计算平均绝对值。
            contribution=features[cols].sum(axis=1)
            checks.append([h,group,contribution.abs().mean()])
        for date in ['2018-05-17 16:00','2018-05-24 12:00','2018-05-30 12:00']:
            for c in features:
                local.append([h,date,c,x.loc[date,c],features.loc[date,c],
                              sh.loc[date,'base'],sh.loc[date,'raw'],p.loc[date,'actual']])
        threshold={1:15,4:56}[h]
        idx=p.index
        masks={'全部':idx>=b.FIRST,'4月':idx.month==4,'5月':idx.month==5,
               '前52天':idx<'2018-05-23','末9天':idx>='2018-05-23'}
        rng=np.random.default_rng(25)
        # 按天配对重抽连续七天的块。相邻小时有关联，不能独立抽取。
        draws=(rng.integers(61,size=(5000,9,1))+np.arange(7)).reshape(5000,-1)[:,:61]%61
        for period,mask in masks.items():
            part=p[mask]
            y=part.actual
            for key in ['M0','M2','M5','M6','M7','opt']+['no_'+k for k in GROUP]:
                main.append(dict(h=h,period=period,model=key,**b.metrics(y,part[key],threshold)))
            if period=='全部':
                for key in ['M6']+['no_'+k for k in GROUP]:
                    err=(part[key]-y).abs()-(part.opt-y).abs()
                    delta=err.resample('D').sum().values
                    orders=y.resample('D').sum().values
                    sim=100*delta[draws].sum(1)/orders[draws].sum(1)
                    ab.append([h,key,100*err.sum()/y.sum(),*np.quantile(sim,[.025,.975]),(delta>0).sum()])
            for prefix in ['Q','R']:
                vals=part[[prefix+str(q) for q in QUANT]].to_numpy()
                bad=(np.diff(vals,axis=1)<-1e-10).any(axis=1)
                intervals.append([h,period,prefix,len(y),bad.sum(),bad.mean()*100,
                                  100*((y>=vals[:,0])&(y<=vals[:,-1])).mean(),
                                  (vals[:,-1]-vals[:,0]).mean()])
                for q in QUANT:
                    key=prefix+str(q)
                    err=y-part[key]
                    loss=np.maximum(q/100*err,(q/100-1)*err)
                    quant.append(dict(h=h,period=period,model=key,coverage=100*(err<=0).mean(),
                                      pinball=loss.mean(),short=err.clip(lower=0).sum(),
                                      excess=(-err).clip(lower=0).sum(),**b.metrics(y,part[key],threshold)))
    def save(rows,name,cols=None):
        frame=pd.DataFrame(rows,columns=cols.split() if cols else None)
        frame.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
    save(main,'scores')
    save(ab,'paired','h model delta low high wins')
    save(quant,'quantiles')
    save(intervals,'crossing','h period type n crossed rate interval50_90 width')
    save(local,'cases','h date feature value phi base raw actual')
    save(importance,'global','h feature mean_abs positive_fraction')
    save(checks,'groups','h group mean_abs')


if __name__=='__main__':
    score()
