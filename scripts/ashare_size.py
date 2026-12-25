"""Size premium diagnostics from archived CH-3 and Chinese index data."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

from quant.statistics import evaluate

SOURCE = "https://www.mingshiim.com/static/"
ROOT = Path("data/ashare/academic")
FILES = {
    "CH3_factors_monthly_202610.xlsx":"57291f3702dae934c2564ced2da5837f4d4b64ac24a087a37a789eb4f21615c3",
    "Size_Value_Six_Portifolio_202610.xlsx":"477e641c41b4a1ac59ed47271ff26eec5f48844e68df74f1f933b4f317a1c313",
}


def workbook(name, fetch=False):
    """Read the two pinned, numeric, single-sheet workbooks without an Excel runtime."""
    path = ROOT/name
    download = fetch and not path.exists()
    if download:
        with urlopen(SOURCE+name,timeout=25) as stream:
            raw = stream.read()
    else:
        raw = path.read_bytes()
    if sha256(raw).hexdigest()!=FILES[name]:
        raise ValueError(f"changed workbook: {name}")
    if download:
        ROOT.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as out:
            out.write(raw)
    with ZipFile(path) as source:
        strings = [v.text for v in ElementTree.fromstring(source.read("xl/sharedStrings.xml")).iterfind(".//{*}t")]
        sheet = ElementTree.fromstring(source.read("xl/worksheets/sheet1.xml"))
        rows = [[c.findtext("{*}v") for c in row] for row in sheet.findall(".//{*}row")]
    cols = [strings[int(v)] for v in rows[0]]
    table = pd.DataFrame(rows[1:],columns=cols)
    table.index = pd.to_datetime(table.pop("mnthdt"),format="%Y%m%d")
    table = table.astype(float)
    dates = pd.date_range("2000-01-31","2026-10-31",freq="ME")
    if not table.index.equals(dates) or not np.isfinite(table).all().all():
        raise ValueError("bad monthly data")
    return table


def academic(fetch=False):
    factors, groups = [workbook(name,fetch) for name in FILES]
    for size in ("S","B"):
        np.testing.assert_allclose(groups[size+"Value"]-groups[size+"Growth"],
                                   groups[size+"VMG"],atol=.00016)
    return pd.DataFrame(dict(SMB=factors.SMB, small_growth=groups.SGrowth-groups.BGrowth,
                             small_value=groups.SValue-groups.BValue))


def inference(data):
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError("invalid dates")
    stats = evaluate(data.to_numpy())
    result = []
    for name, row in zip(data,stats["columns"]):
        x = data[name]
        result.append(dict(spread=name, months=len(x), first=str(x.index[0].date()),
            last=str(x.index[-1].date()), mean_monthly=x.mean(), positive_share=(x>0).mean(),
            hac_p=row["hac_p"], by_adjusted=row["fdr_by"],
            ci_lower=row["bootstrap_mean_ci95"][0], ci_upper=row["bootstrap_mean_ci95"][1]))
    return pd.DataFrame(result)


def index_panel(indices):
    prices = pd.DataFrame({name: indices[name].close for name in ("000300","000905","000852")})
    if (prices.empty or not prices.index.is_unique or not prices.index.is_monotonic_increasing
            or not np.isfinite(prices).all().all() or (prices<=0).any().any()):
        raise ValueError("index calendar mismatch")
    month = prices.resample("ME").last().pct_change(fill_method=None).iloc[1:]
    if month.isna().any().any():
        raise ValueError("missing calendar month")
    spreads = month[["000905","000852"]].sub(month["000300"],axis=0)
    annual = (1+month).groupby(month.index.year).prod()-1
    annual["months"] = month.groupby(month.index.year).size()
    wealth = prices/prices.iloc[0]
    result = pd.DataFrame(dict(net=wealth.iloc[-1]-1,
        cagr=wealth.iloc[-1]**(365.2425/(prices.index[-1]-prices.index[0]).days)-1,
        max_drawdown=(wealth/wealth.cummax()-1).min(),
        first=prices.index[0].date(),last=prices.index[-1].date()))
    return result,annual,spreads


if __name__=="__main__":
    import argparse
    args=argparse.ArgumentParser()
    args.add_argument("--fetch",action="store_true")
    print(inference(academic(args.parse_args().fetch)).to_string(index=False))
