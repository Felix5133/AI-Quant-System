"""Fixed industry rank weights for the R24 valuation concentration study."""
import pandas as pd

from scripts.cn_book_price import add_book_price
from scripts.r7_prune import ORIGINAL, score


# Units out of 600 for each nonvaluation factor, E/P and B/P respectively.
WEIGHTS = {
    "v30": (140, 90, 90),
    "v25": (150, 75, 75),
    "v20": (160, 60, 60),
    "ep15": (150, 90, 60),
    "bp15": (150, 60, 90),
}


def scores(x):
    """Keep the R23 reference unchanged and rank peers on each signal date."""
    baseline = add_book_price(x, score(x, ORIGINAL["200-500"]))
    raw = pd.DataFrame(dict(profit=x.new_profit/x.new_book,
                            cash=(x.new_cash-x.new_profit)/x.new_book,
                            low_vol=-x.vol, volume=x.adv, impact=-x.impact,
                            ep=x.new_profit/x.mv, bp=x.new_book/x.mv))
    ranks = raw.groupby([x.date, x.sector], sort=False).rank(pct=True)
    quality = (ranks.profit + ranks.cash)/2
    liquidity = (ranks.volume + ranks.impact)/2
    non = quality + ranks.low_vol + liquidity
    result = {"v40": baseline}
    for model, (w, e, b) in WEIGHTS.items():
        result[model] = (non*w + ranks.ep*e + ranks.bp*b)/600
    return pd.DataFrame(result, index=x.index)
