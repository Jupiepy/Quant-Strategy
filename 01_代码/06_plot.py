# -*- coding: utf-8 -*-
"""NOA 十档累计收益图（PIL 绘制，替代 matplotlib）"""
import pandas as pd, numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = r"C:\Users\26383\Documents\deepseek-harness\default-workspace"
OUT = BASE + r"\结果\NOA累计收益.png"
p = pd.read_pickle(BASE + r"\data\port_canon.pkl")
EWn, VWn = p["EWn"], p["VWn"]

FONT = r"C:\Windows\Fonts\msyh.ttc"
FB = r"C:\Windows\Fonts\msyhbd.ttc"
W, H = 1500, 1060
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
COLORS = {1: (196, 61, 61), 2: (219, 122, 74), 3: (226, 168, 76), 4: (203, 196, 95),
          5: (176, 183, 100), 6: (137, 176, 116), 7: (104, 168, 137), 8: (78, 152, 158),
          9: (63, 130, 168), 10: (46, 92, 150)}


def f(sz, bold=False):
    return ImageFont.truetype(FB if bold else FONT, sz)


def draw_panel(box, pairs, title, ylab="累计净值"):
    x0, y0, x1, y1 = box
    d.rectangle([x0, y0, x1, y1], outline=(210, 214, 222))
    allv = np.concatenate([s.dropna().values for _, s, _c in pairs])
    lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
    pad = (hi - lo) * 0.08 or 0.1
    lo, hi = lo - pad, hi + pad
    for i in range(5):
        yy = y0 + (y1 - y0) * i / 4
        val = hi - (hi - lo) * i / 4
        d.line([x0, yy, x1, yy], fill=(238, 240, 244))
        d.text((x0 - 12, yy), f"{val:.2f}", font=f(19), fill=(120, 126, 138), anchor="rm")
    d.text((x0 - 12, y0 - 26), ylab, font=f(19), fill=(120, 126, 138), anchor="lm")
    d.text(((x0 + x1) / 2, y0 - 52), title, font=f(27, True), fill=(28, 36, 52), anchor="mm")
    idx = None
    for _n, s, col in pairs:
        s = s.dropna()
        if idx is None:
            idx = list(s.index)
        n = len(s)
        pts = [(x0 + (x1 - x0) * i / max(n - 1, 1), y1 - (y1 - y0) * (v - lo) / (hi - lo))
               for i, v in enumerate(s.values)]
        d.line(pts, fill=col, width=3)
    if idx:
        k = max(len(idx) // 6, 1)
        for i in range(0, len(idx), k):
            px = x0 + (x1 - x0) * i / max(len(idx) - 1, 1)
            d.text((px, y1 + 12), str(idx[i])[:7], font=f(18), fill=(120, 126, 138), anchor="ma")


d.text((60, 34), "NOA 十分组组合累计收益", font=f(40, True), fill=(22, 30, 46))
d.text((62, 88), "A 股，剔除金融业与 ST；每年 6 月底按上年年报 NOA 分十组，持有 7 月至次年 6 月",
       font=f(21), fill=(110, 116, 128))

cum = (1 + EWn).cumprod()
draw_panel((120, 180, 1440, 540), [(g, cum[g], COLORS[int(g)]) for g in cum.columns],
           "等权组合：D1（最低 NOA）→ D10（最高 NOA）累计净值")

ls_ew = (1 + (EWn[10] - EWn[1]).dropna()).cumprod()
ls_vw = (1 + (VWn[10] - VWn[1]).dropna()).cumprod()
draw_panel((120, 700, 1440, 990),
           [("EW", ls_ew, (196, 61, 61)), ("VW", ls_vw, (46, 92, 150))],
           "多空组合（D10 − D1）累计净值，2021-07 ~ 2026-06")

lx, ly = 300, 585
for g in [1, 3, 5, 7, 9, 10]:
    d.line([lx, ly, lx + 34, ly], fill=COLORS[g], width=4)
    d.text((lx + 44, ly), f"D{g}", font=f(20), fill=(60, 66, 78), anchor="lm")
    lx += 96
d.line([1000, ly, 1034, ly], fill=(196, 61, 61), width=4)
d.text((1044, ly), "多空 等权", font=f(20), fill=(60, 66, 78), anchor="lm")
d.line([1180, ly, 1214, ly], fill=(46, 92, 150), width=4)
d.text((1224, ly), "多空 市值加权", font=f(20), fill=(60, 66, 78), anchor="lm")

img.save(OUT)
print("saved", OUT)
