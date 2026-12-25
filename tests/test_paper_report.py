import json

import pandas as pd
import pytest

from quant.paper_report import render, spark
from quant.research import digest


def test_unverified_source_rejected(tmp_path):
    status = tmp_path / "status.json"
    status.write_text('{"live":true}')
    (tmp_path / "complete.json").write_text(json.dumps({"status.json":digest(status)}))
    with pytest.raises(ValueError, match="historical"):
        render(tmp_path)
    status.write_text('{"live":false}')
    with pytest.raises(ValueError, match="changed"):
        render(tmp_path)


def test_missing_week_breaks_line():
    curve = spark("周",pd.Series([.5,.4,None,.3,.1]),".2f","red")
    assert "M300.0" in curve
    assert "nan" not in curve
    assert "无可用区间" in spark("周",pd.Series([float("nan")]),".2f","red")
