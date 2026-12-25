"""Rebuild the previous research panel without changing any original snapshots."""
from pathlib import Path
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.cn_universe import prepare

OLD = Path("experiments/d4318164467045069904fc9e23ec82c8")


def rebuild(root):
    panel, pool, signals, _, _ = prepare(root)
    if len(signals) != 72:
        raise ValueError("wrong baseline dates")
    old = pd.read_parquet(checked(OLD,"universe.parquet"))
    pd.testing.assert_frame_equal(old, pool.drop(columns="control").reset_index(drop=True),
                                  check_exact=True)
    panel.to_parquet(root/"history.parquet", compression="zstd")
    save(root/"rebuild.json",dict(rows=len(panel), codes=pool.code.nunique(),
        baseline=digest(OLD/"complete.json"), source=digest(Path(__file__))))
    print(len(panel),len(pool))


if __name__=="__main__":
    with attempt(OLD,"cn_panel_reconstruction") as out:
        rebuild(out)
