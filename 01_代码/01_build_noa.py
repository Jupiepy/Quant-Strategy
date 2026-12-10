# -*- coding: utf-8 -*-
"""从 CSMAR 资产负债表(FS_Combas) 构造 NOA 指标，并合并行业/所有制。

NOA = (有息负债 + 所有者权益合计 - 货币资金) / 资产总计
    等价于 (经营资产 - 经营负债) / 总资产
"""
import sys, time, os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "data", "资产负债表", "FS_Combas.xlsx")
CO = os.path.join(BASE, "data", "公司文件225701800", "TRD_Co.xlsx")
OUT = os.path.join(BASE, "data", "noa_annual.pkl")

COLS = {
    0: "Stkcd", 2: "Accper", 3: "Typrep",
    6: "che",      # 货币资金
    80: "at",      # 资产总计
    81: "stl",     # 短期借款
    115: "dln1",   # 一年内到期的非流动负债
    119: "ltl",    # 长期借款
    121: "bond",   # 应付债券
    150: "be_p",   # 归母权益
    151: "mi",     # 少数股东权益
    152: "be",     # 所有者权益合计
}

t0 = time.time()
print("reading", SRC, flush=True)
df = pd.read_excel(SRC, header=None, usecols=list(COLS), skiprows=3, engine="openpyxl")
df.columns = [COLS[c] for c in df.columns]
print("raw rows", len(df), "%.1fs" % (time.time() - t0), flush=True)

# 仅合并报表；仅年报（统计截止日 12-31）
df = df[df["Typrep"].astype(str).str.strip() == "A"].copy()
df["Accper"] = pd.to_datetime(df["Accper"], errors="coerce")
df = df[df["Accper"].dt.month == 12]
df["year"] = df["Accper"].dt.year
print("annual rows", len(df), "years", df["year"].min(), "-", df["year"].max(), flush=True)

num = ["che", "at", "stl", "dln1", "ltl", "bond", "be_p", "mi", "be"]
for c in num:
    df[c] = pd.to_numeric(df[c], errors="coerce")

debt = df[["stl", "ltl", "bond", "dln1"]].fillna(0).sum(axis=1)   # 有息负债
df["noa"] = (debt + df["be"].fillna(df["be_p"] + df["mi"].fillna(0)) - df["che"]) / df["at"]

# 基本过滤：总资产>0，NOA 在合理区间
df = df[df["at"] > 0]
df = df[df["noa"].between(-3, 3)]
df = df.dropna(subset=["noa"])
print("after filter", len(df), flush=True)

# 合并行业与所有制
co = pd.read_excel(CO, header=None, usecols=[0, 6, 8, 14, 19], skiprows=3, engine="openpyxl")
co.columns = ["Stkcd", "ind_a", "ind_c", "listdt", "ownership"]
co["Stkcd"] = co["Stkcd"].astype(str).str.zfill(6)
df["Stkcd"] = df["Stkcd"].astype(str).str.zfill(6)
df = df.merge(co, on="Stkcd", how="left")

df[["Stkcd", "year", "noa", "at", "be", "che", "ind_a", "ind_c", "listdt", "ownership"]].to_pickle(OUT)
print("saved", OUT, len(df), "%.1fs" % (time.time() - t0), flush=True)

# 描述统计
print(df.groupby("year")["noa"].agg(["count", "mean", "std", "min", "median", "max"]).tail(12).to_string())
print(df["ownership"].value_counts().head(8).to_string())
print(df["ind_a"].dropna().astype(str).str[0].value_counts().to_string())
