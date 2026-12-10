# -*- coding: utf-8 -*-
"""
07 ST 稳健性：用与 04_pipeline.py 完全相同的口径（NOA∈(-3,3)、剔除金融、6 月建仓、等权/市值加权），
分别计算「剔除 ST 期间」与「不剔除 ST」的多空组合，输出 表10_ST稳健性.csv。

说明：主样本（04）已剔除 ST 期间观测；本脚本给出不剔除时的对照，用于稳健性检验。
"""
import os

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)


def _find_data(start):
    d = start
    for _ in range(5):
        cand = os.path.join(d, "data")
        if os.path.exists(os.path.join(cand, "noa_annual.pkl")):
            return cand
        d = os.path.dirname(d)
    raise SystemExit("找不到 data/（需含 noa_annual.pkl）")


BASE = _find_data(_HERE)
OUT = os.path.join(_PKG, "02_结果")
os.makedirs(OUT, exist_ok=True)
RF = 0.015 / 12

ret = pd.read_pickle(os.path.join(BASE, "ret_month2.pkl"))
noa = pd.read_pickle(os.path.join(BASE, "noa_annual.pkl"))
stf = pd.read_pickle(os.path.join(BASE, "st_flag.pkl"))

ret["stkcd"] = ret["stkcd"].astype(str).str.zfill(6)
noa["stkcd"] = noa["Stkcd"].astype(str).str.zfill(6)
stf["stkcd"] = stf["stkcd"].astype(str).str.zfill(6)
noa = noa[~noa["ind_c"].isin(["J66", "J67", "J68", "J69"])].copy()

ret = ret.sort_values(["stkcd", "ym"])
ret["w"] = ret.groupby("stkcd")["msmvosd"].shift(1)
ret["ret_ex"] = ret["mretwd"] - RF
ret = ret.merge(stf, on=["stkcd", "ym"], how="left")
ret["st"] = ret["st"].fillna(0)

# ST 覆盖情况（只统计真正处于 ST 状态的股票-月）
n_st = int((ret["st"] == 1).sum())
n_code = int(ret.loc[ret["st"] == 1, "stkcd"].nunique())
print("ST 期间股票-月观测:", n_st, " 涉及股票:", n_code)


def june_panel(Y, data):
    j = data[(data["y"] == Y) & (data["m"] == 6)][["stkcd", "msmvosd", "msmvttl"]]
    b = noa[noa["year"] == Y - 1].dropna(subset=["noa"])[["stkcd", "noa", "be"]]
    m = j.merge(b, on="stkcd", how="inner")
    m = m[(m["msmvttl"] > 0) & (m["be"] > 0) & (m["noa"].between(-3, 3))].copy()
    m["grp"] = pd.qcut(m["noa"], 10, labels=False, duplicates="drop") + 1
    return m


def holdings(Y, data):
    m = june_panel(Y, data)
    h = data[((data["y"] == Y) & (data["m"] >= 7)) | ((data["y"] == Y + 1) & (data["m"] <= 6))]
    h = h.merge(m, on="stkcd", how="inner", suffixes=("", "_s"))
    return h


def nw_t(x, L=6):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)  # 转 ndarray，避免按标签对齐
    n = len(x)
    mu = x.mean()
    e = x - mu
    g0 = (e ** 2).sum() / n
    s = g0
    for l in range(1, L + 1):
        gl = (e[l:] * e[:-l]).sum() / n
        s += 2 * (1 - l / (L + 1)) * gl
    se = np.sqrt(s / n)
    return mu, mu / se if se > 0 else np.nan, n


def long_short(data):
    ew, vw = [], []
    for Y in range(2021, 2026):
        h = holdings(Y, data)
        if h.empty:
            continue
        ew.append(h.groupby(["ym", "grp"])["ret_ex"].mean().unstack())
        vw.append(h.groupby(["ym", "grp"]).apply(
            lambda g: np.nan if g["w"].sum() <= 0 else (g["ret_ex"] * g["w"]).sum() / g["w"].sum(),
            include_groups=False).unstack())
    ew = pd.concat(ew).sort_index().dropna(axis=1)
    vw = pd.concat(vw).sort_index().dropna(axis=1)
    return ew[ew.columns.max()] - ew[ew.columns.min()], vw[vw.columns.max()] - vw[vw.columns.min()]


rows = []
for label, data in [("不剔除 ST", ret), ("剔除 ST（主样本）", ret[ret["st"] == 0])]:
    for w, s in zip(["等权", "市值加权"], long_short(data)):
        mu, t, n = nw_t(s)
        rows.append(dict(样本=label, 加权=w, 月均=mu * 100, t值=t, 月数=n))

t10 = pd.DataFrame(rows)
t10.to_csv(os.path.join(OUT, "表10_ST稳健性.csv"), index=False,
           float_format="%.2f", encoding="utf-8-sig")
print("\n===== 表10 ST 稳健性（2021-07~2026-06，多空 D10-D1）=====")
print(t10.round(2).to_string(index=False))
