"""Step 4d analysis: noise and drift of the voltage inside each 30 s low-current hold, before and from loop 89.

Run from the project root, after step 1:  python analysis/step4d_hold_drift.py
Read-only: prints the numbers in DECISIONS.md (Data notes, step 4d). Normal (30-row) holds, steps 0 to 18,
clean window. tail_sd: standard deviation of the last 10 rows; drift: mean of the last 10 rows minus the 10 rows
before; settle: last 10 rows minus the first 5.
"""
import numpy as np, pandas as pd
from pemwe import checkup, config
pd.set_option("display.width", 200)
raw = checkup.load_checkups()
raw = raw[(raw.step % 2 == 0) & (raw.step <= 18) & (raw.t < config.T_CLEAN_MAX_H)]
K = checkup.KEYS
n = raw.groupby(K)["t"].transform("size")
h = raw[n == 30].copy()                    # normal holds only
h["k"] = h.groupby(K).cumcount()           # row 0..29 in the hold
h["late"] = h.loop >= 89
h["i_set"] = np.asarray(config.I_SET)[h.step // 2]
g = h.groupby(K + ["late", "i_set"])
s = pd.DataFrame({
    "tail_sd_mV": 1000 * h[h.k >= 20].groupby(K)["V"].std(),
    "drift_mV": 1000 * (h[h.k >= 20].groupby(K)["V"].mean() - h[(h.k >= 10) & (h.k < 20)].groupby(K)["V"].mean()),
    "first_last_mV": 1000 * (h[h.k >= 20].groupby(K)["V"].mean() - h[h.k < 5].groupby(K)["V"].mean()),
}).join(g.size().reset_index().set_index(K)[["late", "i_set"]])
print("within each 30 s hold, low steps, clean window (median; |drift| = last 10 s minus the 10 s before):")
out = s.groupby(["late", "i_set"]).agg(tail_sd=("tail_sd_mV", "median"), drift=("drift_mV", "median"),
                                       drift_abs_p90=("drift_mV", lambda x: x.abs().quantile(0.9)),
                                       settle=("first_last_mV", "median"))
print(out.round(2).to_string())
