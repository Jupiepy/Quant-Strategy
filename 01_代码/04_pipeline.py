# -*- coding: utf-8 -*-
"""
NOA 异象：一次性跑完全部结果（口径统一）
样本：A股 markettype∈{1,4,16}，剔除金融业 J66-J69，剔除 ST 期间，NOA∈(-3,3)
输出：结果/*.csv
"""
import os
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)


def _find_data(start):
    """从代码目录往上找含 noa_annual.pkl 的 data 目录（数据不随仓库分发时需自行放置）。"""
    d = start
    for _ in range(5):
        cand = os.path.join(d, "data")
        if os.path.exists(os.path.join(cand, "noa_annual.pkl")):
            return cand
        d = os.path.dirname(d)
    raise SystemExit("找不到 data/（需含 noa_annual.pkl 等预处理结果）")


BASE = _find_data(_HERE)
OUT = os.path.join(_PKG, "02_结果")
os.makedirs(OUT, exist_ok=True)
RF = 0.015 / 12
os.chdir(BASE)

# ---------------- 数据 ----------------
ret = pd.read_pickle("ret_month2.pkl")
noa = pd.read_pickle("noa_annual.pkl")
stf = pd.read_pickle("st_flag.pkl")

noa["stkcd"] = noa["Stkcd"].astype(str).str.zfill(6)
noa = noa[~noa["ind_c"].isin(["J66", "J67", "J68", "J69"])].copy()
noa["ind1"] = noa["ind_c"].str[0]

ret = ret.sort_values(["stkcd", "ym"])
ret["w"] = ret.groupby("stkcd")["msmvosd"].shift(1)
ret["ret_ex"] = ret["mretwd"] - RF
ret = ret.merge(stf, on=["stkcd", "ym"], how="left")
ret["st"] = ret["st"].fillna(0)
ret = ret[ret["st"] == 0]

IND = {"A": "农林牧渔", "B": "采矿业", "C": "制造业", "D": "电力热力", "E": "建筑业",
       "F": "批发零售", "G": "交通运输", "H": "住宿餐饮", "I": "信息传输软件",
       "J": "金融业", "K": "房地产", "L": "租赁商务", "M": "科研技术", "N": "水利环境",
       "O": "居民服务", "P": "教育", "Q": "卫生", "R": "文化体育", "S": "综合"}


# ---------------- 每年 6 月建仓面板 ----------------
def june_panel(Y):
    j = ret[(ret["y"] == Y) & (ret["m"] == 6)][["stkcd", "msmvosd", "msmvttl"]]
    b = noa[noa["year"] == Y - 1].dropna(subset=["noa"])[
        ["stkcd", "noa", "be", "ownership", "ind1"]]
    m = j.merge(b, on="stkcd", how="inner")
    m = m[(m["msmvttl"] > 0) & (m["be"] > 0) & (m["noa"].between(-3, 3))].copy()
    m["bm"] = m["be"] / (m["msmvttl"] * 1000)
    m["lnsize"] = np.log(m["msmvosd"])
    m["noa_rank"] = m["noa"].rank(pct=True)
    m["bm_rank"] = m["bm"].rank(pct=True)
    m["size_rank"] = m["msmvosd"].rank(pct=True)
    m["grp"] = pd.qcut(m["noa"], 10, labels=False, duplicates="drop") + 1
    m["sz3"] = pd.qcut(m["size_rank"], 3, labels=["小", "中", "大"])
    m["noa3"] = pd.qcut(m["noa_rank"], 3, labels=["低", "中", "高"])
    m["sz2"] = np.where(m["size_rank"] > 0.5, "B", "S")
    m["bm3"] = pd.qcut(m["bm_rank"], [0, .3, .7, 1], labels=["L", "N", "H"]).astype(str)
    m["cell"] = m["sz2"] + m["bm3"]
    return m


def holdings(Y):
    m = june_panel(Y)
    h = ret[((ret["y"] == Y) & (ret["m"] >= 7)) | ((ret["y"] == Y + 1) & (ret["m"] <= 6))]
    h = h.merge(m, on="stkcd", how="inner", suffixes=("", "_s"))
    return h


def vw(g):
    w = g["w"]
    return np.nan if w.sum() <= 0 else (g["ret_ex"] * w).sum() / w.sum()


def nw(x, L=6):
    x = pd.Series(x).dropna().values
    n = len(x)
    mu = x.mean()
    e = x - mu
    v = (e ** 2).mean()
    for l in range(1, min(L, n - 1) + 1):
        v += 2 * (1 - l / (L + 1)) * (e[l:] * e[:-l]).mean()
    se = np.sqrt(v / n)
    return dict(n=n, mean=mu, t=mu / se,
                sharpe=mu / x.std() * np.sqrt(12) if x.std() > 0 else np.nan,
                cum=(1 + x).prod() - 1)


def ols_nw(y, X, L=6):
    y = np.asarray(y, float); X = np.asarray(X, float)
    n, k = X.shape
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ y
    e = y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        G = Xe[l:].T @ Xe[:-l]
        S += w * (G + G.T)
    V = inv @ S @ inv
    return b, b / np.sqrt(np.diag(V))


# ---------------- 1. 三因子 ----------------
fac = []
for Y in range(2002, 2026):
    m = june_panel(Y)
    if len(m) < 200:
        continue
    h = holdings(Y)
    r = h.groupby(["ym", "cell"]).apply(vw, include_groups=False).unstack()
    if not {"SL", "SN", "SH", "BL", "BN", "BH"}.issubset(r.columns):
        continue
    r["SMB"] = r[["SL", "SN", "SH"]].mean(axis=1) - r[["BL", "BN", "BH"]].mean(axis=1)
    r["HML"] = r[["SH", "BH"]].mean(axis=1) - r[["SL", "BL"]].mean(axis=1)
    r["MKT"] = ret[ret["ym"].isin(r.index)].groupby("ym").apply(vw, include_groups=False)
    fac.append(r[["MKT", "SMB", "HML"]])
fac = pd.concat(fac).sort_index()
fac.to_pickle("factors_canon.pkl")
fac.to_csv(os.path.join(OUT, "因子均值.csv"), float_format="%.4f")
print("三因子:", fac.index.min(), "~", fac.index.max(), len(fac), "月")
print(fac.mean().round(4).to_string())


# ---------------- 2. 十档组合 ----------------
def decile_panel(Y0, Y1):
    ew, ww = [], []
    for Y in range(Y0, Y1 + 1):
        m = june_panel(Y)
        if len(m) < 100:
            continue
        h = holdings(Y)
        ew.append(h.groupby(["ym", "grp"])["ret_ex"].mean().unstack())
        ww.append(h.groupby(["ym", "grp"]).apply(vw, include_groups=False).unstack())
    return pd.concat(ew).sort_index(), pd.concat(ww).sort_index()


EWn, VWn = decile_panel(2021, 2025)
EWo, VWo = decile_panel(2002, 2014)
EWf, VWf = decile_panel(2002, 2025)

tab = pd.DataFrame({"等权_2021_2026": EWn.mean() * 100,
                    "市值加权_2021_2026": VWn.mean() * 100,
                    "等权_2002_2015": (EWo.mean() * 100).reindex(range(1, 11)),
                    "市值加权_2002_2015": (VWo.mean() * 100).reindex(range(1, 11))})
tab.index.name = "组"
tab.to_csv(os.path.join(OUT, "表3_十档月均收益.csv"), float_format="%.2f", encoding="utf-8-sig")
print("\n===== 表3 十档月均收益(%) =====")
print(tab.round(2).to_string())


# ---------------- 3. 多空统计与 alpha ----------------
def ls_stats(series, fac_df):
    s = series.dropna()
    out = nw(s)
    f = fac_df.reindex(s.index).fillna(0)
    X1 = np.column_stack([np.ones(len(s)), f["MKT"].values])
    b1, s1 = ols_nw(s.values, X1)
    X3 = np.column_stack([np.ones(len(s)), f["MKT"].values, f["SMB"].values, f["HML"].values])
    b3, s3 = ols_nw(s.values, X3)
    return dict(月均=out["mean"] * 100, t值=out["t"], 月数=out["n"],
                夏普=out["sharpe"], 累计=out["cum"] * 100,
                CAPM_alpha=b1[0] * 100, CAPM_t=s1[0],
                FF3_alpha=b3[0] * 100, FF3_t=s3[0],
                beta_mkt=b3[1], smb=b3[2], hml=b3[3])

rows = []
for lab, s in [("等权 2021-2026", EWn[10] - EWn[1]),
               ("市值加权 2021-2026", VWn[10] - VWn[1]),
               ("等权 2002-2015", EWo[10] - EWo[1]),
               ("市值加权 2002-2015", VWo[10] - VWo[1])]:
    d = ls_stats(s, fac)
    d["组合"] = lab
    rows.append(d)
t4 = pd.DataFrame(rows)[["组合", "月均", "t值", "月数", "夏普", "累计",
                        "CAPM_alpha", "CAPM_t", "FF3_alpha", "FF3_t", "beta_mkt", "smb", "hml"]]
t4.to_csv(os.path.join(OUT, "表4_多空与alpha.csv"), index=False, float_format="%.2f", encoding="utf-8-sig")
print("\n===== 表4 多空组合 =====")
print(t4.round(2).to_string(index=False))

# 分区间
rows = []
for lab, s in [("2021-07~2023-12", VWn[10] - VWn[1]),
               ("2024-01~2026-06", VWn[10] - VWn[1]),
               ("2021-07~2026-06", VWn[10] - VWn[1])]:
    if lab == "2021-07~2023-12":
        s = s[s.index <= "2023-12"]
    elif lab == "2024-01~2026-06":
        s = s[s.index >= "2024-01"]
    d = nw(s)
    rows.append(dict(区间=lab, 月均=d["mean"] * 100, t值=d["t"], 夏普=d["sharpe"], 月数=d["n"]))
t5 = pd.DataFrame(rows)
t5.to_csv(os.path.join(OUT, "表5_分区间.csv"), index=False, float_format="%.2f", encoding="utf-8-sig")
print("\n===== 表5 分区间（市值加权多空）=====")
print(t5.round(2).to_string(index=False))

# 年段（等权，全样本）
rows = []
for a, b in [(2002, 2006), (2007, 2011), (2012, 2016), (2017, 2021), (2022, 2026)]:
    s = (EWf[10] - EWf[1]).dropna()
    s = s[(s.index >= f"{a}-01") & (s.index <= f"{b}-12")]
    d = nw(s)
    rows.append(dict(区间=f"{a}-{b}", 月均=d["mean"] * 100, t值=d["t"], 月数=d["n"]))
t6 = pd.DataFrame(rows)
t6.to_csv(os.path.join(OUT, "表6_分年段.csv"), index=False, float_format="%.2f", encoding="utf-8-sig")
print("\n===== 表6 分年段（等权多空）=====")
print(t6.round(2).to_string(index=False))

# ---------------- 4. 描述统计 ----------------
rows = []
for Y in range(2021, 2026):
    m = june_panel(Y)
    q = m["noa"].quantile([.05, .25, .5, .75, .95])
    rows.append(dict(年份=Y, 公司数=len(m), 均值=m["noa"].mean(), 标准差=m["noa"].std(),
                     P5=q[.05], P25=q[.25], 中位数=q[.5], P75=q[.75], P95=q[.95]))
t1 = pd.DataFrame(rows)
t1.to_csv(os.path.join(OUT, "表1_NOA分布.csv"), index=False, float_format="%.3f", encoding="utf-8-sig")
print("\n===== 表1 NOA 分布 =====")
print(t1.round(3).to_string(index=False))

pool = []
for Y in range(2021, 2026):
    m = june_panel(Y)
    fwd = ret[((ret["y"] == Y) & (ret["m"] >= 7)) | ((ret["y"] == Y + 1) & (ret["m"] <= 6))]
    fr = fwd.groupby("stkcd")["mretwd"].apply(lambda s: (1 + s).prod() - 1)
    m["fwd_ret"] = m["stkcd"].map(fr)
    pool.append(m)
p = pd.concat(pool)
corr = pd.DataFrame({"Pearson": p[["noa", "lnsize", "bm", "fwd_ret"]].corr()["noa"],
                     "Spearman": p[["noa", "lnsize", "bm", "fwd_ret"]].corr(method="spearman")["noa"]})
corr.to_csv(os.path.join(OUT, "表2_相关系数.csv"), float_format="%.3f", encoding="utf-8-sig")
print("\n===== 表2 NOA 与其他变量相关系数 =====")
print(corr.round(3).to_string())

# ---------------- 5. 双变量 ----------------
rows = []
for Y in range(2021, 2026):
    m = june_panel(Y)
    if len(m) < 100:
        continue
    h = holdings(Y)
    rows.append(h.groupby(["ym", "sz3", "noa3"]).apply(vw, include_groups=False)
                .unstack(["sz3", "noa3"]))
dbl = pd.concat(rows).sort_index()
t7 = (dbl.mean() * 100).unstack().round(2)
t7.loc["高减低"] = [nw(dbl[(s, "高")] - dbl[(s, "低")])["mean"] * 100 for s in ["小", "中", "大"]]
t7.loc["高减低t"] = [nw(dbl[(s, "高")] - dbl[(s, "低")])["t"] for s in ["小", "中", "大"]]
t7.index.name = "sz3\\noa3"
t7.to_csv(os.path.join(OUT, "表7_双变量排序.csv"), float_format="%.2f", encoding="utf-8-sig")
print("\n===== 表7 双变量（size × NOA，市值加权月均%）=====")
print(t7.round(2).to_string())
tt = {s: nw(dbl[(s, "高")] - dbl[(s, "低")]) for s in ["小", "中", "大"]}
print("高减低 t 值:", {k: round(v["t"], 2) for k, v in tt.items()})

# ---------------- 6. 分行业 ----------------
rows = []
for Y in range(2021, 2026):
    m = june_panel(Y)
    if len(m) < 100:
        continue
    h = holdings(Y)
    h = h[h["ind1"] != "J"]
    for ind, g in h.groupby("ind1"):
        r = g.groupby(["ym", "noa3"]).apply(vw, include_groups=False).unstack()
        if {"低", "高"}.issubset(r.columns):
            rows.append(pd.DataFrame({"ind": ind, "ls": r["高"] - r["低"]}))
ind = pd.concat(rows).pivot_table(index="ym", columns="ind", values="ls")
rows = []
for c in ind.columns:
    d = nw(ind[c])
    rows.append(dict(行业=IND.get(c, c), 代码=c, 月均=d["mean"] * 100, t值=d["t"], 月数=d["n"]))
t8 = pd.DataFrame(rows).sort_values("月均", ascending=False)
t8.to_csv(os.path.join(OUT, "表8_分行业.csv"), index=False, float_format="%.2f", encoding="utf-8-sig")
print("\n===== 表8 分行业（NOA 高减低）=====")
print(t8.round(2).to_string(index=False))

# ---------------- 7. Fama-MacBeth ----------------
coefs = []
for Y in range(2021, 2026):
    m = june_panel(Y)
    if len(m) < 100:
        continue
    h = holdings(Y).dropna(subset=["noa_rank", "lnsize", "bm_rank"])
    for ym, g in h.groupby("ym"):
        if len(g) < 100:
            continue
        X = np.column_stack([np.ones(len(g)), g["noa_rank"].values,
                             (g["lnsize"] - g["lnsize"].mean()).values, g["bm_rank"].values])
        coefs.append(np.linalg.lstsq(X, g["ret_ex"].values, rcond=None)[0])
coefs = pd.DataFrame(coefs, columns=["截距", "NOA", "lnsize", "BM"])
rows = []
for c in coefs.columns:
    d = nw(coefs[c])
    rows.append(dict(变量=c, 月均系数=d["mean"] * 100, t值=d["t"]))
t9 = pd.DataFrame(rows)
t9.to_csv(os.path.join(OUT, "表9_FamaMacBeth.csv"), index=False, float_format="%.3f", encoding="utf-8-sig")
print("\n===== 表9 Fama-MacBeth（截面月份数 %d）=====" % len(coefs))
print(t9.round(3).to_string(index=False))

# ---------------- 8. 保存组合序列供画图 ----------------
pd.to_pickle({"EWn": EWn, "VWn": VWn, "EWo": EWo, "VWo": VWo}, "port_canon.pkl")
print("\n完成，结果已写入:", OUT)
