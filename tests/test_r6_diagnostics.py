import numpy as np
import pandas as pd
import pytest

from scripts.r6_audit import verify
from scripts.r6_bridge import bridge
from scripts.r6_report import annual_diagnostics


def test_selection_execution_and_fee_reconcile_multi_period():
    base=pd.DataFrame(dict(target=[.05,.05],net=[.04,.04],fee=[.01,.01]))
    case=pd.DataFrame(dict(target=[.1,.05],net=[.09,.01],fee=[.01,.03]))
    parts=bridge(case,base)
    np.testing.assert_allclose(parts.sum(),[.05*1.04,-.01*1.09,-.02*1.09],atol=1e-12)
    assert parts.sum().sum()==pytest.approx(1.09*1.01-1.04**2)
    with pytest.raises(ValueError,match="missing paired"):
        bridge(case,base.iloc[1:])


def test_single_exceptional_year_excluded_without_including_recent_months():
    months=pd.date_range("2020-01-31",periods=83,freq="ME")
    data=pd.DataFrame({"x/original/1":0., "x/F/1":0.},index=months)
    data.loc[months[0],"x/F/1"]=.25
    data.loc[months[-1],"x/F/1"]=.99
    annual,loo=annual_diagnostics(data)
    assert len(annual)==7
    assert loo[loo.omitted.eq(2020)].difference.eq(0).all()
    assert loo.difference.max()==pytest.approx(1.25**.2-1)


def test_audit_cannot_reuse_one_run(tmp_path):
    with pytest.raises(ValueError,match="distinct"):
        verify(tmp_path,tmp_path/".")
