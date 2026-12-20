"""阶段一：只读 Olist 订单表。运行 python -m src.prepare。"""
from pathlib import Path
import hashlib
import json
import pandas as pd
import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/'data/raw/olist_orders_dataset.csv'
OUT = ROOT/'data/processed'
SHA = '8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf'
START, END = pd.Timestamp('2017-02-01'), pd.Timestamp('2018-08-29')
CONFIG = json.loads((ROOT/'configs/scenarios.json').read_text(encoding='utf8'))


def grid(events, hours):
    """按自然日零点对齐，每个时间箱包含左边界、排除右边界。"""
    freq = f'{hours}h'
    ticks = pd.date_range(START, END, freq=freq, inclusive='left')
    inside = events[(events >= START) & (events < END)]
    # 仅补齐索引，不插值。无记录不能证明当时业务量一定为零。
    return inside.dt.floor(freq).value_counts().reindex(ticks, fill_value=0)


def build(data, hours):
    x = pd.DataFrame({name: grid(data[name], hours) for name in ['orders', 'approvals']})
    x.index.name = 'start'
    x['end'] = x.index + pd.Timedelta(hours=hours)
    x['as_of'] = x.index.normalize() - pd.Timedelta(hours=8)
    x['split'] = 'train'
    x.loc['2018-04-01':, 'split'] = 'validation'
    x.loc['2018-06-01':, 'split'] = 'test'
    x['warmup'] = x['as_of'] < START + pd.Timedelta(weeks=8)
    for name in ['orders', 'approvals']:
        x[name + '_empty'] = x[name].eq(0)
        # 该日完整性标记需要整天数据，禁止当作当天预测特征。
        x[name + '_day_gap'] = x[name].groupby(x.index.normalize()).transform('sum').eq(0)
    return x.reset_index()


def shifts():
    """在岗矩阵仅定义候选班次，未指派真实员工。休息偏移从 0 开始。"""
    rows = []
    for kind, spec in CONFIG['shifts'].items():
        for start in spec['starts']:
            assert start + spec['duration'] <= 24
            for hour in range(24):
                offset = hour - start
                active = 0 <= offset < spec['duration'] and offset not in spec['break_offsets']
                rows.append([f'{kind}_{start:02}', kind, hour, int(active), spec['cost']])
    return pd.DataFrame(rows, columns=['shift_id','kind','hour','active','shift_cost'])


def main():
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA:
        raise ValueError('原始文件指纹变化，请确认数据版本。')
    cols = ['order_id','order_purchase_timestamp','order_approved_at']
    f = pd.read_csv(RAW, usecols=cols)
    assert len(f)==99441 and f.order_id.is_unique and f.order_id.notna().all()
    data = pd.DataFrame({k:pd.to_datetime(f[col], errors='raise')
                         for k,col in zip(['orders','approvals'],cols[1:])})
    assert data.orders.isna().sum()==0 and data.approvals.isna().sum()==160
    tables = {'demand_1h':build(data,1),'demand_4h':build(data,4),'shift_coverage':shifts()}
    a,b = tables['demand_1h'],tables['demand_4h']
    assert (len(a),len(b)) == (13776,3444)
    for k,total in [('orders',98273),('approvals',98183)]:
        assert a[k].sum()==total and a[k].to_numpy().reshape(-1,4).sum(1).tolist()==b[k].tolist()
    # 一行一个发布日。history_end 是历史可见范围的排他上界。
    days = a[a.start.dt.hour.eq(0)][['start','as_of','split','warmup']].copy()
    days['target_end'] = days.start + pd.Timedelta(days=1)
    days['history_end'] = days.as_of
    # 预热数据不能直接作为训练标签。完整 8 周按决策时刻计算。
    days['ready'] = days.as_of >= START + pd.Timedelta(weeks=8)
    tables['forecast_calendar'] = days
    OUT.mkdir(exist_ok=True,parents=True)
    (ROOT/'reports').mkdir(exist_ok=True)
    with duckdb.connect(str(ROOT/'data/phase1.duckdb')) as db:
        for name,table in tables.items():
            table.to_csv(OUT/f'{name}.csv',index=False)
            db.register('incoming',table)
            db.execute(f'CREATE OR REPLACE TABLE {name} AS SELECT * FROM incoming')
            db.unregister('incoming')
        report=db.sql("""SELECT split, count(*) AS hours, sum(orders)::INT AS orders,
                    sum(approvals)::INT AS approvals, sum(orders_empty)::INT AS empty_hours
                    FROM demand_1h GROUP BY split ORDER BY min(start)""").df()
    report.to_csv(ROOT/'reports/splits.csv',index=False)
    print(report.to_string(index=False))
    print('Ready:',days.groupby('split').ready.sum().to_dict())
    print('Confirmation gaps:',a.loc[a.approvals_day_gap,'start'].dt.date.unique())

if __name__=='__main__':
    main()

