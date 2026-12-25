import numpy as np
import pandas as pd
import pytest

from scripts.r7_prune import failures,weak,reduce_once,score,ORIGINAL
from scripts.r7_light import columns,verify
from scripts.r7_speed import benchmark
from scripts.r3_study import rank_scores


def stats(**updates):
    row=dict(annual=.1,stress=.09,sharpe=.7,drawdown=-.21,turnover=6.)
    return {**row,**updates}


def test_limits_inclusive_but_not_rounded():
    assert failures(stats(annual=.095,stress=.085,sharpe=.65,drawdown=-.23,turnover=6.6),stats())==[]
    assert failures(stats(stress=.0849748745),stats())==["stress"]
    assert failures(stats(turnover=6.601),stats())==["turnover"]
    with pytest.raises(ValueError):
        failures(stats(annual=np.nan),stats())


def test_weak_order_is_signed_and_excludes_cutoff():
    assert weak({"a":.03,"b":.01,"c":-.5},("a","b","c"))==["c","b"]
    with pytest.raises(ValueError):
        weak({"a":np.nan},("a",))


def test_rejection_restores_previous_step_and_limits_cumulative_loss():
    seen=[]
    def evaluate(active):
        seen.append(active)
        return stats(annual=[.1,.096,.092,.096][len(seen)-1])
    final,rows=reduce_once("200-500",dict(quality=.01,low_vol=.2,liquidity=-.02,value=.02),evaluate)
    assert [r["accepted"] for r in rows]==[True,True,False,True]
    assert seen[2]==("low_vol","value")
    assert final==("quality","low_vol")


def test_never_remove_final_factor():
    selected,rows=reduce_once("100-200",dict(low_vol=.01,quality=-.1),lambda factors:stats())
    assert len(rows)==2 and selected==("low_vol",)


@pytest.mark.parametrize("band",ORIGINAL)
def test_light_ranks_match_frozen_scorer_and_skip_unused_inputs(band):
    x=pd.DataFrame(dict(band=band,code=list("abcde"),date=1,sector=list("AAABB"),
        vol=[2,2,3,4,5],new_book=2.,new_profit=[4.,1.,0.,2.,-1.],new_cash=3.,
        adv=[2,2,4,1,1],impact=1.,mv=2.))
    active=ORIGINAL[band]
    expected=rank_scores(x,band,"new","sector")[0]
    np.testing.assert_array_equal(score(x[columns(active)],active),expected)
    reduced=x[columns(("low_vol",))]
    assert score(reduced,("low_vol",)).notna().all()
    with pytest.raises(ValueError):
        score(x,())


def test_bad_benchmark_and_duplicate_run_fail_closed(tmp_path):
    x=pd.DataFrame({"vol":[1.,2.]})
    with pytest.raises(ValueError,match="misaligned"):
        benchmark(x,lambda v:v.vol,lambda v:v.vol.iloc[::-1])
    with pytest.raises(ValueError,match="repeat"):
        verify(tmp_path,tmp_path/".")
