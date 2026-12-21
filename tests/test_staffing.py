"""3.2 回归测试：python -m pytest -q tests/test_staffing.py"""
import pytest
from src.staffing import integerize, solve, validate, catalogue, project, prepare, run, H, DATES, ids, A, HR
import numpy as np


def test_round():
    assert list(integerize([3.6709,1.7964,.4686,.4686]))==[4,2,0,0]
    assert list(integerize([.5,.5,.5,.5]))==[1,1,0,0]
    with pytest.raises(ValueError):
        integerize([-1,0,0,0])


def test_breaks():
    assert A[:,ids.index('regular_08')].nonzero()[0].tolist()==[8,9,10,11,13,14,15]
    assert A[:,ids.index('temp_20')].sum()==4
    assert project([0,9],[10,1],3)==8  # 早先空闲产能不能结转


def test_empty_and_overload():
    candidates = catalogue()
    assert len(candidates[0])==42924
    for initial in [0,300]:
        d = np.zeros(24,int)
        x,q,b,info = solve(d,initial)
        validate(d,initial,x,q,b,info,candidates)
        assert b[-1]==max(0,initial-250)
    with pytest.raises(ValueError,match='infeasible'):
        solve(d,300,K=0)


def test_future_isolation():
    # 把截点之后八小时及整个次日的真值大幅改写。已下发班次和目标应完全不变。
    f = prepare()
    actual = H.inputs(1).set_index('start').orders.loc[DATES[0]:].copy()
    day = H.DAYS[20]
    before = run(f,actual)[0]
    actual.loc[day-8*HR:day+23*HR] += 77
    after = run(f,actual)[0]
    cols = ids+['objective','opening']
    assert before.loc[:day,cols].equals(after.loc[:day,cols])
    assert before.loc[day,'real_open']!=after.loc[day,'real_open']
