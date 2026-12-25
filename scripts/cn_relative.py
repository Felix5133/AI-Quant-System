"""Point-in-time quarterly flows and industry-relative stock selection."""
import numpy as np
import pandas as pd

from scripts.cn_selection import attach, choose

BANDS = ("100-200", "200-500")
RULES = ("original", "annual", "annual_neutral", "quarter", "quarter_neutral",
         "buffer", "peer", "stress", "capacity", "delay")
FIELDS = ["q_profit", "q_cash", "q_book"]


def trailing(raw):
    """A complete vintage is usable only after all three inputs are observable."""
    table = raw.copy()
    if (table.duplicated(["code", "report_date"]).any() or
            not table.report_date.dt.is_quarter_end.all() or
            table.available_date.isna().any() or (table.available_date <= table.report_date).any()):
        raise ValueError("invalid quarterly releases")
    q = table.report_date.dt.quarter
    year = table.report_date.dt.year
    floor = pd.to_datetime(dict(year=year+1+q.eq(4).astype(int),
        month=q.map({1:4,2:8,3:10,4:5}), day=q.map({1:30,2:31,3:31,4:1})))
    table["known"] = table.available_date.where(table.available_date >= floor, floor)
    table["p"] = year*4+q
    shares = table.report_shares.where(table.report_shares > 0)
    table["cash"] = table.ocfps*shares
    table["q_book"] = table.bps*shares
    series = table.set_index(["code","p"])[["profit","cash","known"]]
    result = [table[q==4].copy()]
    interim = table[q!=4].copy()
    interim["fy"] = interim.report_date.dt.year*4
    interim["prev"] = interim.p-4
    for name in ("fy","prev"):
        interim = interim.join(series.add_suffix("_"+name), on=["code",name], how="inner")
    for name in ("profit","cash"):
        interim[name] = interim[name]+interim[name+"_fy"]-interim[name+"_prev"]
    interim["known"] = interim[["known","known_fy","known_prev"]].max(axis=1)
    result.append(interim)
    full = pd.concat(result, ignore_index=True)
    full = full[["code","report_date","known","profit","cash","q_book"]].rename(
        columns={"report_date":"period_end","known":"available_date",
                 "profit":"q_profit","cash":"q_cash"})
    return full.sort_values(["available_date","code","period_end"])


def panel_scores(pool, releases, industries):
    right = industries[["code","available_date","industry"]].copy()
    # Match a whole vintage. A name absent in the latest snapshot is unknown.
    if right.duplicated(["code","available_date"]).any() or right.available_date.isna().any():
        raise ValueError("ambiguous industry")
    right = right.rename(columns={"available_date":"classified"})
    vintages = right[["classified"]].drop_duplicates().sort_values("classified")
    base = attach(pool, releases, "period_end", FIELDS)
    table = pd.merge_asof(base, vintages, left_on="date", right_on="classified",
                          allow_exact_matches=False).merge(right,on=["classified","code"],
                                                            how="left",validate="m:1")
    table["q_age"] = (table.date-table.period_end).dt.days
    table["industry_age"] = (table.date-table.classified).dt.days
    table["has_quarter"] = (table.q_age.between(1,730) & table.q_book.gt(0) &
                            np.isfinite(table[FIELDS]).all(axis=1))
    table["has_sector"] = table.industry.notna() & table.industry_age.between(1,365)
    table["matched"] = table.has_sector & table.has_quarter
    sample = table.loc[table.matched].copy()
    if sample.empty:
        raise ValueError("no matching releases")
    for neutral in (False, True):
        group = ["date","band"] + (["industry"] if neutral else [])
        def rank(x):
            return x.groupby([sample[k] for k in group],observed=True).rank(pct=True)
        low = rank(-sample.vol)
        liquidity = (rank(sample.adv)+rank(-sample.impact))/2
        for quarterly in (False, True):
            label = ("quarter" if quarterly else "annual") + ("_neutral" if neutral else "")
            if quarterly:
                earnings = sample.q_profit
                profitability = earnings / sample.q_book
                accrual = (sample.q_cash-earnings)/sample.q_book
            else:
                earnings = sample.profit
                profitability = sample.roe
                accrual = (sample.ocfps-sample.eps)/sample.bps
            quality = (rank(profitability)+rank(accrual))/2
            value = rank(earnings/sample.mv)
            score = (low+liquidity+quality+value)/4
            defensive = .8*low+.2*quality if quarterly else low
            sample[label] = score.where(sample.band.eq(BANDS[1]),defensive)
    return table, sample


def seats(counts):
    """Target the equal-stock sector mix, with <= 5% per name."""
    total = counts.sum()
    if total < 30 or counts.min() < 1:
        raise ValueError("insufficient names")
    desired = counts*30/total
    n = ((counts*20+total-1)//total).astype(int)
    while n.sum() < 30:
        n.loc[(desired-n).where(n<counts).idxmax()] += 1
    return n


def targets(sample, band, rule, dates):
    if rule == "original":
        return choose(sample, dates, "low_vol" if band == BANDS[0] else "buffer")
    if rule not in RULES:
        raise ValueError(rule)
    neutral = rule not in ("annual","quarter")
    key = {"peer":"control","buffer":"quarter_neutral","stress":"quarter_neutral",
           "capacity":"quarter_neutral","delay":"quarter_neutral"}.get(rule,rule)
    multiple = 1 if band==BANDS[0] else 2
    if rule in ("buffer","stress","capacity","delay"):
        multiple += 1
    if rule=="peer":
        multiple = 1
    if not pd.DatetimeIndex(sample.date.unique()).sort_values().equals(dates):
        raise ValueError("incomplete dates")
    ordered = sample.sort_values(["date",key,"code"], ascending=[True,False,True])
    previous, history = set(), {}
    for date, group in ordered.groupby("date"):
        if len(group)<30:
            raise ValueError("insufficient names")
        selected = {}
        if neutral:
            counts = group.groupby("industry").size()
            allocation = seats(counts)
            groups = [(block.code.tolist(),allocation.loc[name])
                      for name,block in group.groupby("industry")]
        else:
            groups = [(group.code.tolist(),30)]
        for codes,n in groups:
            keep = [c for c in codes[:n*multiple] if c in previous]
            picks = (keep + [c for c in codes if c not in keep])[:n]
            selected.update(dict.fromkeys(picks,len(codes)/len(group)/n))
        previous = set(selected)
        if max(selected.values())>.050000001 or not np.isclose(sum(selected.values()),1):
            raise ValueError("invalid weights")
        history[date] = selected
    return history
