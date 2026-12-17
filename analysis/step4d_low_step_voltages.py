"""Step 4d analysis: is the catalyst-part noise in the low-step HFR (i x HFR) or in the low-step voltages?

Run from the project root, after steps 1 to 4d part 1:  python analysis/step4d_low_step_voltages.py
Read-only: prints the numbers in DECISIONS.md (Data notes, step 4d). Also a variant split whose low-step i x HFR
uses the curve's 3 A/cm² HFR instead of each step's own HFR (for comparison only; the split is not changed).
"""
import numpy as np, pandas as pd
from pemwe import config
pd.set_option("display.width", 200)
r = pd.read_parquet(config.CHECKUP_PARQUET)
c = pd.read_parquet(config.CURVES_T_PARQUET)
C = ["tech", "loop", "cyc"]
okc = c[(c.reason == "ok") & c.clean & ~c.event_overlap & ~c.first_after_event][C + ["t", "V", "i", "HFR", "resistance", "catalyst", "rest"]]
low = r[r.i_set <= 0.1 + 1e-9].merge(okc[C], on=C)
low["late"] = low.loop >= 89
x = low[["tech", "loop", "cyc", "step", "i_set", "late", "V", "HFR", "f_cross", "i"]].copy()
x["iR_mV"] = 1000 * x.i * x.HFR / 1000
x["V_mV"] = 1000 * x.V
p = x.merge(x.assign(loop=x.loop + 1), on=["tech", "loop", "cyc", "step"], suffixes=("", "_p"))
for col in ["V_mV", "HFR", "iR_mV", "f_cross"]:
    p["d_" + col] = p[col] - p[col + "_p"]
print("std of loop-to-loop changes at the low steps, before (False) and from (True) loop 89:")
for col, unit in [("d_V_mV", "V (mV)"), ("d_HFR", "HFR (mOhm cm2)"), ("d_iR_mV", "i x HFR (mV)")]:
    print(" ", unit); print(p.groupby(["late", "i_set"])[col].std().unstack().round(2).to_string())
print("\nmedian HFR (mOhm cm2) at each low step vs the 3 A/cm2 HFR, loops >= 89:")
top = okc.set_index(C)["HFR"]
x["HFR_top"] = x.set_index(C).index.map(top)
print((x[x.late].groupby("i_set").apply(lambda g: (g.HFR - g.HFR_top).median())).round(1).to_dict())
print("crossing frequency f_cross (Hz) at the low steps, median and 5-95% by period:")
print(x.groupby(["late", "i_set"])["f_cross"].median().unstack().round(0).to_string())

# variant: iR correction at the low steps with the curve's 3 A/cm2 HFR instead of each step's own HFR
low["y_top"] = low.V - low.i * low.set_index(C).index.map(top).to_numpy() / 1000 - config.E_REV_V
low["x"] = np.log10(low.i)
def fit(g):
    b, a = np.polyfit(g.x, g.y_top, 1); return pd.Series({"a": a, "b": b})
f = low.groupby(C).apply(fit).reset_index()
v = okc.merge(f, on=C)
v["cat_topHFR"] = v.a + v.b * np.log10(v.i)
v["tafel_topHFR"] = 1000 * v.b
pv = v.assign(loop=v.loop + 1)
m = v.merge(pv, on=C, suffixes=("", "_p"))
m["period"] = pd.cut(m.t, [0, 2500, 5000, 7500, 10000, 13600])
out = pd.DataFrame({
    "cat (own HFR)": 1000 * (m.catalyst - m.catalyst_p),
    "cat (3 A/cm2 HFR)": 1000 * (m.cat_topHFR - m.cat_topHFR_p),
    "period": m.period})
print("\nvariant: std of loop-to-loop d catalyst (mV) with the low-step iR from the 3 A/cm2 HFR:")
print(out.groupby("period", observed=True).std().round(2).to_string())
lv = v[v.t < 13600]
print("Tafel slope with the 3 A/cm2 HFR: median", round(lv.tafel_topHFR.median(), 1), "mV/dec; catalyst part median",
      round(1000 * lv.cat_topHFR.median(), 1), "mV vs", round(1000 * lv.catalyst.median(), 1), "mV with each step's own HFR")
