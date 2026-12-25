import pandas as pd
import pytest

from quant.research_report import audit_month


def test_even_a_small_retired_allocation_must_be_rejected():
    names=list("abcdefgh")
    rows=pd.DataFrame(dict(candidate=names,before="retired"))
    decision=dict(deployable=False,through="2024-04-29 23:00:00+00:00",
                  weights=dict.fromkeys(names,0.),states=dict.fromkeys(names,"retired"))
    weights=pd.DataFrame(0.,index=[0,1],columns=names)
    audit_month(rows,decision,weights,"2024-05")
    decision["weights"]["a"]=.01
    with pytest.raises(ValueError,match="inactive"):
        audit_month(rows,decision,weights,"2024-05")
    decision["through"]="2024-05-01 00:00:00+00:00"
    with pytest.raises(ValueError,match="cutoff"):
        audit_month(rows,decision,weights,"2024-05")
