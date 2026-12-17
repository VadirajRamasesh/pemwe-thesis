"""Step 5 analysis: how the recovery after start-stop behaves (by part, cycle and age; does it come back each loop?).

Run from the project root, after steps 1 to 4c:  python analysis/step5_recovery.py
Read-only: prints numbers for DECISIONS.md (Data notes, step 5).

- Same base as the 15 Dec check (pemwe.recovery.check_15dec): split curves, technique 5 minus technique 3 of the
  same loop and cycle, 3 A/cm², t of the technique 3 curve < 13,600 h, measured values (no 80 °C correction,
  no shift). All pairs; the effect of leaving out flagged curves is printed at the end.
- Differences in mV (HFR in mΩ·cm², temperature in K); medians.
"""
import numpy as np
import pandas as pd

from pemwe import config

c = pd.read_parquet(config.CURVES_T_PARQUET)
c = c[c["reason"] == "ok"].copy()
c["catalyst_rest"] = c["catalyst"] + c["rest"]
FLAGS = ["event_overlap", "first_after_event", "T_unreliable"]
c["flagged"] = c[FLAGS].any(axis=1)
m = c[c["tech"] == 3].merge(c[c["tech"] == 5], on=["loop", "cyc"], suffixes=("_3", "_5"))
m = m[m["t_3"] < config.T_CLEAN_MAX_H]


def d(part, scale=1000.0):
    return scale * (m[f"{part}_5"] - m[f"{part}_3"])


print(f"Pairs: {len(m)} in {m['loop'].nunique()} loops; time from technique 3 to technique 5: "
      f"median {(m['t_5'] - m['t_3']).median():.1f} h")
dv = d("V")
print(f"Loops where technique 5 is lower: {(dv.groupby(m['loop']).mean() < 0).sum()} (mean of the cycles), "
      f"{(dv.groupby(m['loop']).median() < 0).sum()} (median of the cycles)")
print("By part (mV): " + ", ".join(f"{p} {d(p).median():+.2f}" for p in ["V", "resistance", "catalyst_rest", "catalyst", "rest"])
      + f"; HFR {d('HFR', 1.0).median():+.2f} mΩ·cm²; temperature {d('T', 1.0).median():+.2f} K")
print("By cycle, V (mV): " + ", ".join(f"cycle {k} {g.median():+.2f}" for k, g in dv.groupby(m["cyc"])))
bins = [0, 2_500, 5_000, 7_500, 10_000, 13_600]
age = pd.cut(m["t_3"], bins, right=False)
print("By age, V (mV): " + ", ".join(f"{iv.left:,}-{iv.right:,} h {g.median():+.2f} (n {len(g)})"
                                       for iv, g in dv.groupby(age, observed=True)))
print("Pairs with t of technique 5 < cut-off, V (mV): " + ", ".join(
    f"{cut:,} h {dv[m['t_5'] < cut].median():+.2f} (n {(m['t_5'] < cut).sum()})" for cut in config.CUTOFFS_H))

# Does it come back each loop? technique 3 of loop k+1 against technique 5 of loop k (same cycle)
t3, t5 = c[c["tech"] == 3], c[c["tech"] == 5]
nxt = t5.merge(t3.assign(loop=t3["loop"] - 1), on=["loop", "cyc"], suffixes=("_5", "_3next"))
nxt = nxt[nxt["t_3next"] < config.T_CLEAN_MAX_H]
same = t3.merge(t3.assign(loop=t3["loop"] - 1), on=["loop", "cyc"], suffixes=("", "_next"))
same = same[same["t_next"] < config.T_CLEAN_MAX_H]
print(f"Technique 3 of loop k+1 minus technique 5 of loop k, V: {1000 * (nxt['V_3next'] - nxt['V_5']).median():+.2f} mV "
      f"(n {len(nxt)}); technique 3 loop to loop (ageing per loop): {1000 * (same['V_next'] - same['V']).median():+.2f} mV "
      f"(n {len(same)})")

# Within technique 5: does the voltage creep back over the three cycles?
w = t5[t5["t"] < config.T_CLEAN_MAX_H].pivot_table(index="loop", columns="cyc", values="V")
print(f"Within technique 5, V: cycle 1 - cycle 0 {1000 * (w[1] - w[0]).median():+.2f} mV, "
      f"cycle 2 - cycle 0 {1000 * (w[2] - w[0]).median():+.2f} mV (n {len((w[2] - w[0]).dropna())} loops)")
w3 = t3[t3["t"] < config.T_CLEAN_MAX_H].pivot_table(index="loop", columns="cyc", values="V")
print(f"Within technique 3, V: cycle 1 - cycle 0 {1000 * (w3[1] - w3[0]).median():+.2f} mV, "
      f"cycle 2 - cycle 0 {1000 * (w3[2] - w3[0]).median():+.2f} mV")

# Leaving out pairs with a flagged curve (event overlap, first after an event, unreliable temperature)
keep = ~(m["flagged_3"] | m["flagged_5"])
print(f"Without flagged pairs: {keep.sum()} pairs, V {dv[keep].median():+.2f} mV, "
      f"resistance {d('resistance')[keep].median():+.2f} mV (all pairs: {dv.median():+.2f}, {d('resistance').median():+.2f})")
print(f"Spread of the pairs, V: 10th to 90th percentile {np.percentile(dv, 10):+.2f} to {np.percentile(dv, 90):+.2f} mV")
