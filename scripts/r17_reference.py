"""Standalone public PB snapshot for diagnostics only, pinned to the archived footer."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import subprocess

import pandas as pd
import pyarrow.parquet as pq

from quant.research import digest, save
from quant.workflow import attempt
from scripts import cn_daily

REV = "dd9fad9ad9c7a468f570d527df195b0e32bf01c7"
URL = cn_daily.URL.replace("/main/", f"/{REV}/")+"valuation.parquet"


def fetch(start, size):
    data = subprocess.check_output(["curl","-q","-fsSL","--max-time","45","--retry","2",
        "--max-filesize",str(size),"-r",f"{start}-{start+size-1}",URL])
    if len(data)!=size:
        raise ValueError("unexpected range size")
    return data


def snapshot(dest):
    footer = cn_daily.ROOT/"valuation.tail"
    cn_daily.verify(footer,cn_daily.CHECKS[footer.name])
    tail = footer.read_bytes()
    offset = cn_daily.VAL_BYTES-len(tail)
    if fetch(offset,len(tail))!=tail:
        raise ValueError("different snapshot")
    local = cn_daily.valuation(False)
    meta = local.metadata
    column = meta.schema.names.index("pb_mrq")

    def download(i):
        col = meta.row_group(i).column(column)
        start = col.dictionary_page_offset or col.data_page_offset
        path = dest/f"pb-{i}.bin"
        with path.open("xb") as f:
            f.write(fetch(start,col.total_compressed_size))
        return start,path

    stream = BytesIO()
    stream.seek(offset)
    stream.write(tail)
    with ThreadPoolExecutor(2) as pool:
        for start,path in pool.map(download,range(meta.num_row_groups)):
            stream.seek(start)
            stream.write(path.read_bytes())
    reader = pq.ParquetFile(stream)
    result = []
    for i in range(meta.num_row_groups):
        ids = local.read_row_group(i,columns=["date","stock_code"])
        pb = reader.read_row_group(i,columns=["pb_mrq"])["pb_mrq"]
        col = meta.row_group(i).column(column)
        if len(pb)!=len(ids) or pb.null_count!=col.statistics.null_count:
            raise ValueError("column mismatch")
        frame = ids.append_column("pb_mrq",pb).to_pandas()
        if frame.pb_mrq.min()!=col.statistics.min or frame.pb_mrq.max()!=col.statistics.max:
            raise ValueError("valuation extrema mismatch")
        frame = frame[frame.date.between("2019-12-31","2025-11-30")]
        result.append(frame)
    data = pd.concat(result,ignore_index=True).rename(columns={"stock_code":"code"})
    if data.duplicated(["date","code"]).any():
        raise ValueError("duplicate quote")
    data.to_parquet(dest/"reference.parquet",index=False)
    print(len(data),data.pb_mrq.notna().sum(),"observed")
    save(dest/"source.json",dict(url=URL,footer=digest(footer),keys=cn_daily.ST_HASH,
        code=digest(Path(__file__)),diagnostic_only=True,deploy=False,holdout=False))


if __name__=="__main__":
    with attempt(cn_daily.ROOT,"r17_reference") as folder:
        snapshot(folder)
