"""Ex-post liquidity decomposition. No portfolio construction or tuning."""
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts import r4_attribution, r4_ic, r3_study

SIGNALS = ["adv", "neg_impact", "liquidity"]
FIELDS = SIGNALS + ["partial_"+name for name in SIGNALS]


def correlations(x):
    """Industry-relative ranks, residualizing both sides within each month and band."""
    if x.empty:
        return dict.fromkeys(FIELDS, np.nan)
    data = x.assign(neg_impact=-x.impact, low_vol=-x.vol)
    cols = ["adv", "neg_impact", "gain", "low_vol", "mv"]
    ranks = data.groupby("sector")[cols].rank(pct=True)
    combined = ranks[["adv", "neg_impact"]].mean(axis=1)
    ranks["liquidity"] = combined.groupby(data.sector).rank(pct=True)
    centered = ranks - ranks.groupby(data.sector).transform("mean")
    matrix = centered[SIGNALS+["gain"]].to_numpy()
    controls = centered[["low_vol", "mv"]].to_numpy()
    slopes = np.linalg.lstsq(controls, matrix, rcond=None)[0]
    residuals = matrix-controls@slopes

    def coefficients(values):
        norms = np.linalg.norm(values, axis=0)
        # Vanishing residuals are unidentifiable, including exact collinearity.
        valid = norms > 1e-12*np.sqrt(len(x))
        return [v@values[:, -1]/(norms[i]*norms[-1]) if valid[i] and valid[-1] else np.nan
                for i,v in enumerate(values[:, :-1].T)]

    return dict(zip(FIELDS, coefficients(matrix)+coefficients(residuals)))


def analyze(pool):
    reference = r4_ic.analyze(pool)
    rows = []
    for (band,month),part in pool.groupby(["band","month"], observed=True, sort=True):
        x = part[part.groupby("sector").code.transform("size").gt(1)].reset_index(drop=True)
        rows.append(dict(band=band, month=month, names=len(x), **correlations(x)))
    result = pd.DataFrame(rows)
    keys = ["band","month","names"]
    pd.testing.assert_frame_equal(result[keys],reference[keys])
    np.testing.assert_allclose(result.liquidity,reference.liquidity,rtol=0,atol=1e-12,equal_nan=True)
    return result


def run(dest):
    source = r4_attribution.RUN
    files = [source/"complete.json", r4_attribution.ROOT/"complete.json",
             Path(__file__),Path(r4_ic.__file__),Path(r4_attribution.__file__),Path(r3_study.__file__)]
    save(dest/"plan.json",dict(inputs={p.name if p.suffix==".py" else p.as_posix():digest(p)
                                     for p in files},deploy=False,holdout=False,controls=["low_vol","mv"]))
    pool,_ = r4_attribution.outcomes(pd.read_parquet(checked(source,"sample.parquet")))
    result = analyze(pool)
    expected = pd.period_range("2020-01","2026-11",freq="M")
    if set(result.band)!=set(r3_study.BANDS) or any(
            not pd.PeriodIndex(group.month,freq="M").equals(expected)
            for _,group in result.groupby("band")):
        raise ValueError("incomplete date coverage")
    result.to_csv(dest/"monthly.csv",index=False)
    for label,keys in [("annual",["band",result.month.dt.year.rename("year")]),("overall",["band"])]:
        grouping = result.groupby(keys)[FIELDS]
        summary = grouping.mean().join(grouping.count().add_suffix("_months"))
        summary.to_csv(dest/(label+".csv"))
        print(summary[FIELDS].round(5).to_string())


if __name__=="__main__":
    with attempt(r4_attribution.RUN,"cn_r5_liquidity") as dest:
        run(dest)
