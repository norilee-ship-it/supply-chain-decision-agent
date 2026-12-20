"""先运行 python -m src.prepare，再以 python -m pytest -q 检查磁盘产物。"""
import duckdb
import pandas as pd
from src.prepare import ROOT, OUT, START, END, grid, CONFIG

a,b=[pd.read_csv(OUT/f'demand_{h}h.csv', parse_dates=['start','end','as_of']) for h in (1,4)]

def test_boundary():
    t=pd.Series([START-pd.Timedelta(seconds=1),START,START+pd.Timedelta(hours=4),END])
    x=grid(t,4)
    assert x.sum()==2 and x.iloc[:2].tolist()==[1,1]

def test_regular():
    for df,h in [(a,1),(b,4)]:
        assert df.start.tolist()==list(pd.date_range(START,END,freq=f'{h}h',inclusive='left'))
        assert (df.end-df.start==pd.Timedelta(hours=h)).all()

def test_granularity():
    for k in ['orders','approvals']:
        pd.testing.assert_series_equal(a.groupby(a.start.dt.floor('4h'))[k].sum(),b.set_index('start')[k])

def test_missing():
    assert [x.orders_empty.sum() for x in (a,b)]==[2126,57]
    assert not a.orders_day_gap.any()
    assert a.approvals_day_gap.sum()==120

def test_split():
    assert a.groupby('split').orders.sum().to_dict()==dict(train=65509,validation=13812,test=18952)
    assert len(b[b.split=='test'])==534

def test_cutoff():
    cal=pd.read_csv(OUT/'forecast_calendar.csv',parse_dates=['start','as_of','history_end'])
    assert (cal.start-cal.as_of==pd.Timedelta(hours=8)).all()
    assert (cal.as_of==cal.history_end).all()
    assert cal[cal.ready].start.min()==pd.Timestamp('2017-03-30')
    assert (cal.ready==~cal.warmup).all()
    assert a.loc[a.end<=cal.iloc[-1].as_of,'start'].max().hour==15

def test_shifts():
    x=pd.read_csv(OUT/'shift_coverage.csv')
    assert len(x)==264 and not x.duplicated(['shift_id','hour']).any()
    assert x.groupby('shift_id').active.sum().value_counts().to_dict()=={7:5,4:6}
    assert x.query("shift_id=='regular_00' and hour==4").active.item()==0

def test_parameters():
    assert CONFIG['source']=='simulated'
    for override in CONFIG['scenarios'].values():
        values=CONFIG['base'] | override
        assert values['budget']>0 and values['productivity']>0
        assert min(values['regular_cap'],values['temp_cap'])>=0

def test_database():
    with duckdb.connect(str(ROOT/'data/phase1.duckdb'),read_only=True) as db:
        assert len(db.sql("show tables").fetchall())==4
        assert db.sql("select sum(orders),sum(approvals) from demand_4h").fetchall()==[(98273,98183)]

