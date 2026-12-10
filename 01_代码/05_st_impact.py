# -*- coding: utf-8 -*-
"""03 的配套：构造股票-月 ST 标记（输出 st_flag.pkl），并做初步的剔除前后对比。

更严格、与主回归同口径的对照见 07_st_sensitivity.py。
"""
import pandas as pd, numpy as np, os

_HERE = os.path.dirname(os.path.abspath(__file__))


def _find_data(start):
    d = start
    for _ in range(5):
        cand = os.path.join(d, "data")
        if os.path.exists(os.path.join(cand, "SPT_Trdchg.xlsx")):
            return cand
        d = os.path.dirname(d)
    raise SystemExit("找不到 data/（需含 SPT_Trdchg.xlsx）")


BASE = _find_data(_HERE)
RF = 0.015 / 12

st = pd.read_excel(os.path.join(BASE, "SPT_Trdchg.xlsx"), header=None, skiprows=3,
                   usecols=[0, 3, 5], names=["stkcd", "chgtype", "execudt"])
st["stkcd"] = st["stkcd"].astype(str).str.zfill(6)
st["date"] = pd.to_datetime(st["execudt"], errors="coerce")
st = st.dropna(subset=["date"])
IN = {"AB", "AD", "AX"}
OUT = {"BA", "CA", "DA"}
st["flag"] = np.where(st["chgtype"].isin(IN), 1, np.where(st["chgtype"].isin(OUT), 0, np.nan))
st = st.dropna(subset=["flag"]).sort_values(["stkcd", "date"])

# 生成股票-月 ST 状态
ret = pd.read_pickle(os.path.join(BASE, "ret_month2.pkl"))
months = ret[["ym"]].drop_duplicates().copy()
months["d"] = pd.to_datetime(months["ym"] + "-01") + pd.offsets.MonthEnd(0)

rows = []
for code, g in st.groupby("stkcd"):
    ms = months[months["d"] >= g["date"].min()]
    if ms.empty:
        continue
    j = pd.merge_asof(ms.sort_values("d"), g[["date", "flag"]].sort_values("date"),
                      left_on="d", right_on="date", direction="backward")
    j["stkcd"] = code
    rows.append(j[["stkcd", "ym", "flag"]])
stflag = pd.concat(rows, ignore_index=True).rename(columns={"flag": "st"})
stflag.to_pickle(os.path.join(BASE, "st_flag.pkl"))
print("股票-月记录（含非 ST 月份）:", len(stflag),
      "其中处于 ST 状态:", int((stflag["st"] == 1).sum()),
      "涉及股票:", int(stflag.loc[stflag["st"] == 1, "stkcd"].nunique()))
print("其中 ST 状态月份占比:", round(stflag["st"].mean(), 3))

noa = pd.read_pickle(os.path.join(BASE, "noa_annual.pkl"))
noa["stkcd"] = noa["Stkcd"].astype(str).str.zfill(6)
noa = noa[~noa["ind_c"].isin(["J66", "J67", "J68", "J69"])]
ret = ret.sort_values(["stkcd", "ym"])
ret["w"] = ret.groupby("stkcd")["msmvosd"].shift(1)
ret["ret_ex"] = ret["mretwd"] - RF
ret = ret.merge(stflag, on=["stkcd", "ym"], how="left")
ret["st"] = ret["st"].fillna(0)


def june_panel(Y):
    j = ret[(ret["y"] == Y) & (ret["m"] == 6)][["stkcd", "msmvosd", "msmvttl", "st"]]
    b = noa[noa["year"] == Y - 1].dropna(subset=["noa"])[["stkcd", "noa", "be"]]
    m = j.merge(b, on="stkcd", how="inner")
    m = m[(m["msmvttl"] > 0) & (m["be"] > 0)]
    m["grp"] = pd.qcut(m["noa"], 10, labels=False, duplicates="drop") + 1
    return m


def vw(g):
    w = g["w"]
    return np.nan if w.sum() <= 0 else (g["ret_ex"] * w).sum() / w.sum()


def nw_t(x, L=6):
    x = pd.Series(x).dropna().values
    n = len(x)
    mu = x.mean()
    e = x - mu
    v = (e ** 2).mean()
    for l in range(1, min(L, n - 1) + 1):
        v += 2 * (1 - l / (L + 1)) * (e[l:] * e[:-l]).mean()
    return mu, mu / np.sqrt(v / n)


def ls_series(Y0, Y1, drop_st):
    rows = []
    for Y in range(Y0, Y1 + 1):
        m = june_panel(Y)
        if len(m) < 100:
            continue
        if drop_st:
            m = m[m["st"] == 0]
        h = ret[((ret["y"] == Y) & (ret["m"] >= 7)) | ((ret["y"] == Y + 1) & (ret["m"] <= 6))].copy()
        h = h.merge(m[["stkcd", "grp"]], on="stkcd", how="inner")
        if drop_st:
            h = h[h["st"] == 0]
        r = h.groupby(["ym", "grp"]).apply(vw, include_groups=False).unstack()
        rows.append(r[10] - r[1])
    return pd.concat(rows).sort_index()


print("\n===== 剔除 ST 前后对比（2021-07~2026-06，市值加权多空）=====")
for lab, d in [("不剔 ST", False), ("剔除 ST", True)]:
    s = ls_series(2021, 2025, d).dropna()
    mu, t = nw_t(s)
    print(f"  {lab}: 月均 {mu*100:5.2f}%  t={t:5.2f}  月数 {len(s)}  累计 {(1+s).prod()-1:6.1%}")

print("\n===== 剔除 ST 前后对比（2002-07~2015-06，等权多空）=====")
for lab, d in [("不剔 ST", False), ("剔除 ST", True)]:
    rows = []
    for Y in range(2002, 2015):
        m = june_panel(Y)
        if len(m) < 100:
            continue
        if d:
            m = m[m["st"] == 0]
        h = ret[((ret["y"] == Y) & (ret["m"] >= 7)) | ((ret["y"] == Y + 1) & (ret["m"] <= 6))].copy()
        h = h.merge(m[["stkcd", "grp"]], on="stkcd", how="inner")
        if d:
            h = h[h["st"] == 0]
        r = h.groupby(["ym", "grp"])["ret_ex"].mean().unstack()
        rows.append(r[10] - r[1])
    s = pd.concat(rows).sort_index().dropna()
    mu, t = nw_t(s)
    print(f"  {lab}: 月均 {mu*100:5.2f}%  t={t:5.2f}  月数 {len(s)}")
