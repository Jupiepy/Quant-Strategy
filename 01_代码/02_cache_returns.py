# -*- coding: utf-8 -*-
"""补 msmvttl 的月度行情缓存"""
import pandas as pd, numpy as np, time, os
BASE = r"C:\Users\26383\Documents\deepseek-harness\default-workspace\data"
t0 = time.time()
cols = [0, 1, 5, 8, 9, 11, 13]
ret = pd.read_excel(os.path.join(BASE, "TRD_Mnth.xlsx"), header=None, skiprows=3, usecols=cols,
                    names=["stkcd", "ym", "prc", "msmvosd", "msmvttl", "mretwd", "markettype"])
ret["stkcd"] = ret["stkcd"].astype(str).str.zfill(6)
ret = ret[ret["markettype"].isin([1, 4, 16])]
ret = ret.dropna(subset=["mretwd", "msmvosd"])
ret["y"] = ret["ym"].str[:4].astype(int)
ret["m"] = ret["ym"].str[5:7].astype(int)
ret = ret[["stkcd", "ym", "y", "m", "prc", "msmvosd", "msmvttl", "mretwd"]]
ret.to_pickle(os.path.join(BASE, "ret_month2.pkl"))
print(ret.shape, round(time.time() - t0, 1))
