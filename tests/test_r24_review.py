import pandas as pd
import pytest

from scripts.r24_review import eligible, targets


def test_style_decline_must_survive_cost_and_risk_limits():
    row = dict(annual=.10,stress=.09,sharpe=.6,drawdown=-.20,turnover=5.,
               value=.35,double_top=.67,target_value=.36,target_top=.68)
    candidate = dict(row,value=.30,double_top=.61,target_value=.32,target_top=.63)
    t = pd.DataFrame([row,candidate,dict(candidate,stress=.084),dict(candidate,drawdown=-.23),
                      dict(candidate,target_top=.68),dict(candidate,turnover=5.51)],
                     index=["v40","pass","cost","risk","target","turn"])
    assert eligible(t).tolist()==[False,True,False,False,False,False]


def test_target_weight_and_tied_midrank():
    x = pd.DataFrame(dict(date=[1]*4,sector=["s"]*4,code=list("abcd"),
                          mv=[1]*4,new_book=[1,2,3,4],new_profit=[1,2,3,4]))
    w = pd.DataFrame(dict(strategy=["m","m"],date=[1,1],code=["a","d"],weight=[.25,.75]))
    row = targets(x,w).iloc[0]
    assert row.target_top==.75 and row.target_value==pytest.approx(.1875)
    x.loc[2,"new_profit"]=4
    assert targets(x,w).target_top.iloc[0]==0
    with pytest.raises(ValueError):
        targets(x,w.assign(code=["a","z"]))
