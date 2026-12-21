"""补充对照：复算原始 M6 的特征贡献与消融，检查结论是否依赖参数。"""
from src.optimize import OUT,BASE,groups,model,fit_rows,read,b,np,pd,Parallel,delayed,parallel_config
from src.opt_scores import frames


def reference(x,y,day):
    t=day-pd.Timedelta(hours=8)
    mask=fit_rows(y,t,('train','validation'))
    train,labels,xt=x.loc[mask],y.loc[mask,'orders'],x.loc[y.as_of==t]
    assert y.loc[mask,'end'].max()==t
    p=pd.DataFrame(index=xt.index)
    original=model(BASE).fit(train,labels)
    raw=original.predict(xt)
    p['M6']=np.maximum(0,raw)
    sh=pd.DataFrame(original.predict(xt,pred_contrib=True),index=xt.index,columns=[*x.columns,'base'])
    np.testing.assert_allclose(sh.sum(axis=1),raw,atol=1e-8)
    sh['raw']=raw
    for group,cols in groups(x).items():
        m=model(BASE).fit(train.drop(columns=cols),labels)
        p['no_'+group]=np.maximum(0,m.predict(xt.drop(columns=cols)))
    return p,sh


def run():
    rows,imp=[],[]
    for h in (1,4):
        x,y=read(h)
        p,sh,_=frames(h)
        with parallel_config(backend='loky',inner_max_num_threads=1):
            result=Parallel(n_jobs=6)(delayed(reference)(x,y,day) for day in b.DAYS)
        ref=pd.concat([v[0] for v in result])
        phi=pd.concat([v[1] for v in result])
        np.testing.assert_allclose(ref.M6,p.M6,atol=1e-7)
        ref.to_csv(OUT/f'ref_{h}h.csv')
        phi.to_csv(OUT/f'ref_shap_{h}h.csv')
        # 两套参数使用相同日期、分组与抽样索引，按天计算差值。
        ix=(np.random.default_rng(25).integers(61,size=(5000,9,1))+np.arange(7)).reshape(5000,-1)[:,:61]%61
        for key,df,sv in [('M6',ref,phi),('opt',p,sh)]:
            for col in x.columns:
                imp.append([h,key,col,sv[col].abs().mean()])
            for group in groups(x):
                reduced=df['no_'+group]
                err=(reduced-p.actual).abs()-(df[key]-p.actual).abs()
                dayerr=err.resample('D').sum().values
                total=p.actual.resample('D').sum().values
                delta=100*dayerr[ix].sum(1)/total[ix].sum(1)
                rows.append([h,key,group,100*(reduced-p.actual).abs().sum()/total.sum(),
                             100*err.sum()/total.sum(),*np.quantile(delta,[.025,.975])])
    pd.DataFrame(rows,columns='h model group WAPE delta low high'.split()).to_csv(OUT/'ablation.csv',index=False)
    pd.DataFrame(imp,columns='h model feature mean_abs'.split()).to_csv(OUT/'importance.csv',index=False)


if __name__=='__main__':
    run()
