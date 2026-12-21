"""冻结已在 2.5 结束前确定的模型与评估协议，不读取测试订单。仅首次运行。"""
import json, hashlib, datetime
from pathlib import Path

root=Path(__file__).resolve().parents[1]
protocol={
 'version':'olist-2.6-v1','parent':'50ad5168d5053f1a939cb2589026ffc6ca4197cf',
 'frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'start':'2018-06-01','stop_exclusive':'2018-08-29','cutoff':'D-1 16:00',
 'history':'expanding daily, only labels with end <= as_of; no within-day revision',
 'horizons':[1,4],'threshold_gt':{'1':15,'4':56},
 'features':json.loads((root/'data/features/feature_names.json').read_text()),
 'M0':'lag168','M2':'same_8w_mean',
 'M5':dict(n_estimators=60,max_depth=12,min_samples_leaf=8,max_features=.7,random_state=24,n_jobs=1),
 'lightgbm':dict(n_estimators=100,learning_rate=.05,num_leaves=15,min_child_samples=40,
        reg_lambda=2.,random_state=24,n_jobs=1,verbosity=-1,deterministic=True,
        force_col_wise=True,colsample_bytree=1.),
 'M6':'regression','slim':'M6 without all same_* features',
 'quantiles':[50,70,80,90],'postprocess':'clip negative to zero; sort Q predictions per row to R',
 'allocation':'8 prior same weeks, (position sum + 1)/(block sum + 4), predicted totals only',
 'primary':'4h M6 allocated to hours using historical shares',
 'rationale':'Validation hourly WAPE 31.08% vs direct M6 31.86%, bias +0.92% vs +2.94%. Retain full features given uncertain ablation effects.',
 'staffing_scenarios':['primary','direct_M6','direct_Q50','direct_R70','direct_R80','direct_R90'],
 'metrics':['hourly WAPE primary','MAE','RMSE','Bias','peak shortfall','coverage','pinball','monthly','daily paired circular bootstrap 7 days 5000 draws seed 26 vs direct M2, direct M6 and allocated M0'],
 'decision':'Report all candidates. Do not change primary on test ranking. Compare fixed routes in simulation. No cost or staffing claims.',
 'files':{f:hashlib.sha256((root/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
          for f in ['src/holdout.py','src/features.py','src/baselines.py','requirements-lock.txt']}
}
path=root/'configs/holdout_v1.json'
with path.open('x',encoding='utf8',newline='\n') as out:
    json.dump(protocol,out,ensure_ascii=False,indent=2)
print(hashlib.sha256(path.read_bytes()).hexdigest())
