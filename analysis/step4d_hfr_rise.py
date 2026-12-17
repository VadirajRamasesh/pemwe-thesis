"""Step 4d analysis: when does the HFR start to rise, compared with the onset of the catalyst-part noise?

Run from the project root, after steps 1 to 4c:  python analysis/step4d_hfr_rise.py
Read-only: prints numbers for DECISIONS.md (Data notes, step 4d). An observation only, not a model input.

- HFR at 3 A/cm², technique 3, cycle 2, clean window, curves without event flags.
- Rising point: flat before a break point, then rising (a straight rise, or a curved one growing with the square
  of the time since the break), fitted by least squares for every break point from 2,000 to 8,000 h in 10 h
  steps, on the data after 1,500 h; the best break point is printed, with the range of break points whose
  residual sum is within 5 % of the best.
- Noise onset: the loop from which the loop-to-loop changes of the catalyst part jump (loop 89, see Data notes),
  and a rolling standard deviation of those changes (9 loops) for comparison.
"""
import numpy as np
import pandas as pd

from pemwe import config

c = pd.read_parquet(config.CURVES_T_PARQUET)
c = c[(c["reason"] == "ok") & c["clean"] & ~c["event_overlap"] & ~c["first_after_event"]]
s = c[(c["tech"] == 3) & (c["cyc"] == 2)].sort_values("loop")
t, hfr = s["t"].to_numpy(), s["HFR"].to_numpy()

mid = t > 1_500  # skip the early fall (the HFR falls until about 1,500 h)
for name, power in [("straight", 1), ("curved (square)", 2)]:
    sse = {}
    for brk in np.arange(2_000, 8_001, 10):
        X = np.c_[np.ones(mid.sum()), np.clip(t[mid] - brk, 0, None) ** power]
        beta, *_ = np.linalg.lstsq(X, hfr[mid], rcond=None)
        sse[brk] = float(np.sum((hfr[mid] - X @ beta) ** 2))
    best = min(sse, key=sse.get)
    near = [b for b, v in sse.items() if v <= 1.05 * sse[best]]
    print(f"HFR (3 A/cm2, technique 3, cycle 2) after 1,500 h, flat then a {name} rise: break point {best} h "
          f"(within 5 % of the best fit: {min(near)} to {max(near)} h)")
for lo, hi in [(1_500, 2_500), (2_500, 3_500), (3_500, 4_500), (4_500, 5_500), (5_500, 6_500), (7_500, 8_500)]:
    w = s[(s["t"] >= lo) & (s["t"] < hi)]["HFR"]
    print(f"  {lo:>5} to {hi:>5} h: median HFR {w.median():6.1f} mOhm cm2 ({len(w)} curves)")

d = s.assign(d_cat=1000 * s["catalyst"].diff())
d = d[s["loop"].diff() == 1]
d["roll_sd"] = d["d_cat"].rolling(9, center=True).std()
print("Rolling standard deviation (9 loops) of the loop-to-loop catalyst-part change, technique 3, cycle 2 (mV):")
print(d.loc[d["loop"].between(80, 100), ["loop", "t", "roll_sd"]].round(1).to_string(index=False))
print(f"Loop 89 starts at {c.loc[c['loop'] == 89, 't'].min():,.0f} h")
