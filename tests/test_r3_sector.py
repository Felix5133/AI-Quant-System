"""No network, no investment decisions."""
import pandas as pd
import pytest

from scripts.r3_sector import FIELDS, normalize


def sample():
    return pd.DataFrame([
        ["2022-08-01","sz.000001","a","J66货币金融服务","证监会行业分类"],
        ["2022-08-01","sh.600002","b","","证监会行业分类"],
        ["2022-08-01","sz.300114","c","C39计算机","证监会行业分类"],
        ["2022-08-01","sh.600010","d","C31黑色金属","证监会行业分类"],
    ], columns=FIELDS)


def test_strict_query_lag_industry_grouping_and_no_future_fill():
    x = normalize(sample(),"2022-11-01")
    assert x.code.tolist()==["000001","600002","302132","600010"]
    assert x.industry.dropna().tolist()==["J","C39","C31-33"]
    assert pd.isna(x.industry.iloc[1])
    assert x.available_date.eq("2022-11-01").all()
    assert x.snapshot_date.eq("2022-08-01").all()
    assert x.industry_code.iloc[-1]=="C31" and "code_name" not in x
    assert str(x.available_date.dtype)=="datetime64[ns]"


def test_future_vintage_and_ambiguous_data_rejected():
    with pytest.raises(ValueError):
        normalize(sample(),"2022-07-31")
    with pytest.raises(ValueError):
        normalize(pd.concat([sample(),sample()]),"2022-12-01")
    damaged=sample()
    damaged.loc[0,"updateDate"]="2022-09-01"
    with pytest.raises(ValueError):
        normalize(damaged,"2022-12-01")


def test_unknown_classification_rejected():
    with pytest.raises(ValueError):
        normalize(sample().assign(industry="C95"),"2022-12-01")
    with pytest.raises(ValueError):
        normalize(sample().assign(industryClassification="其他"),"2022-12-01")
