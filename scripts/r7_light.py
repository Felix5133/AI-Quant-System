"""Read-only compact scoring for a verified pruning decision. No routing to execution."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np

from quant.workflow import attempt,checked
from quant.research import digest,save
from scripts.r7_prune import R3,ORIGINAL,score,plans

NEEDS={"low_vol":("vol",),"quality":("new_profit","new_cash","new_book"),
       "value":("new_profit","mv"),"liquidity":("adv","impact")}


def columns(active):
    return ["band","date","sector","code",*sorted({c for k in active for c in NEEDS[k]})]


def verify(first,second):
    if first.resolve()==second.resolve():
        raise ValueError("repeat run required")
    def read(root):
        request=json.loads((root/"request.json").read_bytes())
        if request["mode"]!="r7_prune" or request["deploy"] or request["id"]!=root.name:
            raise ValueError("invalid run")
        manifest=json.loads((root/"complete.json").read_bytes())
        for name in manifest:
            checked(root,name)
        return manifest
    if read(first)!=read(second):
        raise ValueError("run mismatch")
    rule=json.loads(checked(first,"plan.json").read_bytes())
    for path,sha in rule["inputs"].items():
        if digest(Path(path))!=sha:
            raise ValueError("source changed: "+path)
    selected=json.loads(checked(first,"selection.json").read_bytes())
    if rule["deploy"] or rule["holdout"] or selected["deploy"]:
        raise ValueError("research only")
    return selected["bands"]


def compact(first,second,dest):
    selected=verify(first,second)
    sample=checked(R3,"sample.parquet")
    targets=pd.read_parquet(checked(first,"targets.parquet"))
    records=[]
    for band in ORIGINAL:
        active=selected[band]["active"]
        x=pd.read_parquet(sample,columns=columns(active),filters=[("band","=",band)])
        plan=plans(x,score(x,active).to_frame("score"))["score"]
        key=band+"/"+"+".join(active)
        subset=targets.loc[targets.model.eq(key),["date","code","weight"]]
        pairs=pd.DataFrame([(d,c,w) for d,items in plan.items() for c,w in items.items()],
                           columns=["date","code","weight"])
        pd.testing.assert_frame_equal(pairs,subset.reset_index(drop=True),check_exact=True)
        records.append(pairs.assign(band=band))
        print(band,active,len(x.columns),"input columns",len(pairs),"targets agree")
    save(dest/"source.json",dict(deploy=False,source=digest(first/"complete.json"),
         replica=second.name,code=digest(Path(__file__)),sample=digest(sample)))
    pd.concat(records,ignore_index=True).to_parquet(dest/"targets.parquet",index=False)


def measure(first,second,dest):
    from scripts.r3_study import rank_scores
    from scripts.r7_speed import benchmark
    selected=verify(first,second)
    sample=pd.read_parquet(checked(R3,"sample.parquet"))
    result={}
    for band,original in ORIGINAL.items():
        x=sample[sample.band.eq(band)]
        active=tuple(selected[band]["active"])
        def legacy(frame):
            return rank_scores(frame,band,"new","sector")[0]
        np.testing.assert_array_equal(legacy(x),score(x,original))
        for label,items in [("selected",active),("first_trial",tuple(k for k in original
                              if k!=min(selected[band]["means"],key=selected[band]["means"].get)))]:
            if not items:
                continue
            timing=benchmark(x,legacy,lambda frame:score(frame,items))
            result[band+"/"+label]=dict(factors=items,**timing)
            print(band,label,*(round(timing[k],3) for k in
                  ("original_median_ms","reduced_median_ms","change_pct")))
    save(dest/"timing.json",result)
    save(dest/"source.json",dict(deploy=False,source=digest(first/"complete.json"),
         code=digest(Path(__file__)),timer=digest(Path("scripts/r7_speed.py"))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("first",type=Path)
    parser.add_argument("second",type=Path)
    parser.add_argument("--time",action="store_true")
    args=parser.parse_args()
    with attempt(args.first,"r7_timing" if args.time else "r7_light") as folder:
        (measure if args.time else compact)(args.first,args.second,folder)
