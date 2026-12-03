# -*- coding: utf-8 -*-
"""由「特殊处理变动文件」（SPT_Trdchg）构造股票-月 ST 标记"""
import pandas as pd
import numpy as np
import os

BASE = r"C:\Users\26383\Documents\deepseek-harness\default-workspace\data"

st = pd.read_excel(os.path.join(BASE, "SPT_Trdchg.xlsx"), header=None, skiprows=3,
                   usecols=[0, 3, 5], names=["stkcd", "chgtype", "execudt"])
st["stkcd"] = st["stkcd"].astype(str).str.zfill(6)
st["date"] = pd.to_datetime(st["execudt"], errors="coerce")
st = st.dropna(subset=["date"])

IN = {"AB", "AD", "AX"}    # 进入 ST / *ST
OUT = {"BA", "CA", "DA"}   # 撤销特别处理
st["flag"] = np.where(st["chgtype"].isin(IN), 1,
                      np.where(st["chgtype"].isin(OUT), 0, np.nan))
st = st.dropna(subset=["flag"]).sort_values(["stkcd", "date"])

ret = pd.read_pickle(os.path.join(BASE, "ret_month2.pkl"))
months = ret[["ym"]].drop_duplicates().copy()
months["d"] = pd.to_datetime(months["ym"] + "-01") + pd.offsets.MonthEnd(0)

rows = []
for code, g in st.groupby("stkcd"):
    ms = months[months["d"] >= g["date"].min()].sort_values("d")
    if ms.empty:
        continue
    j = pd.merge_asof(ms, g[["date", "flag"]].sort_values("date"),
                      left_on="d", right_on="date", direction="backward")
    j["stkcd"] = code
    rows.append(j[["stkcd", "ym", "flag"]])

stflag = pd.concat(rows, ignore_index=True).rename(columns={"flag": "st"})
stflag.to_pickle(os.path.join(BASE, "st_flag.pkl"))
print("ST 股票-月观测:", len(stflag), "涉及股票:", stflag["stkcd"].nunique())
