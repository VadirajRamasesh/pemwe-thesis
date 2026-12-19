"""Step 9 check (before 9e): do level steps line up with the scheduled data extractions at 5,057 h and 7,742 h?

Run from the project root, after steps 1 to 5:  python analysis/step9_extraction_steps.py
Read-only: prints numbers for DECISIONS.md (Data notes, step 9: steps at documented events). Hindsight data
(the 13,600 h block and final flags) for description only, never as model input.

1. The 5,057 h extraction (data gap 5,057.913 to 5,058.627 h): the best single level step in 4,300 to 5,900 h
   (check-up means of techniques 3 and 5, 13,600 h block: recovered level, 80 °C; model a + b·t + step after a
   boundary, every boundary with at least 6 check-ups on each side), the step at the gap and its rank.
2. Raw values 250 h either side of the gap (curves.parquet, clean, no first-after-event curve): HFR, resistance
   part, block temperature; and the 13,600 h temperature slope of the resistance part.
3. HFR medians at 3 A/cm², technique 3, cycle 2 (the step 4d selection), with the window split at the gap.
4. How much of the late HFR rise is the step and how much the climb after it: Theil-Sen lines (the median of the
   slopes between all pairs of curves) before the gap (1,500 h, after the early fall, to 5,057.913 h) and after it
   (5,058.627 to 13,600 h); the step = after-line minus before-line at the middle of the gap; the climb = the
   after-line's rise from the gap to 13,600 h. Least squares slopes and window medians as a cross-check.
5. The 7,742 h extraction: data gaps and the longest raw pauses near it; V either side.
6. The V rise between 7,000 and 9,800 h: medians per 200 h, check-up means at 7,230 to 7,520 h (the loops 141 to
   142 dip) and 9,100 to 9,300 h (the drop at loop 177), the best single step and the steps across 7,742 h and
   across 8,039.2 h (start of cold spell 1).
"""
import numpy as np
import pandas as pd

from pemwe import config, flags

GAP = (5_057.913, 5_058.627)  # the 5,057 h extraction (step 4a, events.parquet)
MV = 1000.0

fin = pd.read_parquet(config.FORECAST_INPUT_PARQUET)
blk = fin[fin["cutoff_h"] == config.T_CLEAN_MAX_H]
ck = blk.groupby(["tech", "loop"]).agg(t=("t", "mean"), V=("V", "mean"), resistance=("resistance", "mean"),
                                       catalyst_rest=("catalyst_rest", "mean"), T=("T_used", "mean"),
                                       first=("first_after_event", "any")).reset_index()
ck = ck.sort_values("t").reset_index(drop=True)


def steps(lo, hi, col, n_min=6):
    """Every single level step a + b·t + delta·[after the boundary] in (lo, hi), and the RSS with no step."""
    w = ck[(ck["t"] > lo) & (ck["t"] < hi)].reset_index(drop=True)
    y, t = MV * w[col].to_numpy(), w["t"].to_numpy()
    rows = []
    for k in range(n_min, len(w) - n_min):
        X = np.column_stack([np.ones_like(t), t - t.mean(), (np.arange(len(w)) >= k).astype(float)])
        beta, rss, *_ = np.linalg.lstsq(X, y, rcond=None)
        rows.append({"after_h": t[k - 1], "before_h": t[k], "delta_mV": beta[2], "rss": float(rss[0])})
    X0 = np.column_stack([np.ones_like(t), t - t.mean()])
    return pd.DataFrame(rows), float(np.linalg.lstsq(X0, y, rcond=None)[1][0]), len(w)


def theil_sen(t, y):
    """Median of the slopes between all pairs (t in h, slope per h) and the median intercept."""
    i, j = np.triu_indices(len(t), k=1)
    keep = t[j] != t[i]
    b = float(np.median((y[j] - y[i])[keep] / (t[j] - t[i])[keep]))
    return b, float(np.median(y - b * t))


print("1. The 5,057 h extraction: single level steps in 4,300 to 5,900 h (check-up means, 13,600 h block, 80 C)")
for col in ["resistance", "V", "catalyst_rest"]:
    out, rss0, n = steps(4_300, 5_900, col)
    best = out.loc[out["rss"].idxmin()]
    gap = out[(out["after_h"] < GAP[0]) & (out["before_h"] > GAP[1])].iloc[0]
    print(f"  {col}: {n} check-ups, {len(out)} boundaries; best step {best.after_h:,.1f} to {best.before_h:,.1f} h "
          f"{best.delta_mV:+.2f} mV (RSS {best.rss:.1f}; no step {rss0:.1f}); at the gap {gap.delta_mV:+.2f} mV "
          f"(RSS {gap.rss:.1f}, rank {int((out['rss'] < gap.rss).sum()) + 1})")

print("2. Raw values 250 h either side of the gap (clean curves, no first-after-event curve; medians)")
c = pd.read_parquet(config.CURVES_PARQUET)
c = c[c["clean"] & c["resistance"].notna() & ~c["first_after_event"]]
for tech in (3, 5):
    for side, sel in [("before", (c["t"] > GAP[0] - 250) & (c["t"] < GAP[0])),
                      ("after", (c["t"] > GAP[1]) & (c["t"] < GAP[1] + 250))]:
        w = c[sel & (c["tech"] == tech)]
        print(f"  technique {tech}, {side}: {len(w)} curves, HFR {w['HFR'].median():.2f} mOhm cm2, resistance "
              f"{MV * w['resistance'].median():.2f} mV, block T {w['T'].median():.1f} C")
sl = pd.read_parquet(config.SLOPES_PARQUET)
sl = sl[sl["cutoff_h"] == config.T_CLEAN_MAX_H].set_index("part")
print(f"  temperature slope of the resistance part at 13,600 h: {MV * sl.loc['resistance', 'slope']:+.3f} mV/K "
      f"(so +3 K would lower it by about {3 * MV * abs(sl.loc['resistance', 'slope']):.1f} mV)")

print("3. HFR medians, 3 A/cm2, technique 3, cycle 2 (the step 4d selection), mOhm cm2")
ct = pd.read_parquet(config.CURVES_T_PARQUET)
s = ct[(ct["reason"] == "ok") & ct["clean"] & ~ct["event_overlap"] & ~ct["first_after_event"]
       & (ct["tech"] == 3) & (ct["cyc"] == 2)].sort_values("t")
for lo, hi in [(1_500, 2_500), (3_500, 4_500), (4_500, GAP[0]), (GAP[1], 5_500), (5_500, 6_500), (6_500, 7_500),
               (7_500, 8_500), (12_600, 13_600)]:
    w = s[(s["t"] >= lo) & (s["t"] < hi)]
    print(f"  {lo:>8,.0f} to {hi:>8,.0f} h: {w['HFR'].median():6.1f} ({len(w)} curves, block T {w['T'].median():.1f} C)")

print("4. The late HFR rise: the step at the gap and the climb after it (technique 3, cycle 2)")
mid = 0.5 * (GAP[0] + GAP[1])
pre = s[(s["t"] >= 1_500) & (s["t"] < GAP[0])]
post = s[(s["t"] > GAP[1]) & (s["t"] < config.T_CLEAN_MAX_H)]
(b0, a0), (b1, a1) = (theil_sen(d["t"].to_numpy(), d["HFR"].to_numpy()) for d in (pre, post))
ls0, ls1 = (np.polyfit(d["t"], d["HFR"], 1)[0] for d in (pre, post))
print(f"  median (Theil-Sen) slope before the gap (1,500 to 5,057.9 h, {len(pre)} curves): {1000 * b0:+.2f} mOhm cm2 "
      f"per 1,000 h (least squares {1000 * ls0:+.2f})")
print(f"  median (Theil-Sen) slope after the gap (5,058.6 to 13,600 h, {len(post)} curves): {1000 * b1:+.2f} mOhm cm2 "
      f"per 1,000 h (least squares {1000 * ls1:+.2f})")
at_gap0, at_gap1, at_end = a0 + b0 * mid, a1 + b1 * mid, a1 + b1 * config.T_CLEAN_MAX_H
step, climb = at_gap1 - at_gap0, at_end - at_gap1
print(f"  at the gap: before-line {at_gap0:.2f}, after-line {at_gap1:.2f} -> step {step:+.2f} mOhm cm2; after-line at "
      f"13,600 h {at_end:.2f} -> climb {climb:+.2f}; late rise {step + climb:+.2f}: step {100 * step / (step + climb):.0f} %, "
      f"climb {100 * climb / (step + climb):.0f} %")
last_pre = s[(s["t"] >= 4_500) & (s["t"] < GAP[0])]["HFR"].median()
first_post = s[(s["t"] > GAP[1]) & (s["t"] < 5_500)]["HFR"].median()
end = s[(s["t"] >= 12_600) & (s["t"] < 13_600)]["HFR"].median()
print(f"  cross-check with medians: 4,500 to 5,057.9 h {last_pre:.1f}, 5,058.6 to 5,500 h {first_post:.1f}, "
      f"12,600 to 13,600 h {end:.1f}: step {first_post - last_pre:+.1f}, then {end - first_post:+.1f}")

print("5. The 7,742 h extraction")
t_raw = pd.read_parquet(config.EC_PARQUET, columns=["t"])["t"].to_numpy()
w = np.sort(t_raw[(t_raw > 7_700) & (t_raw < 7_800)])
dt = np.diff(w)
k = np.argsort(dt)[-3:][::-1]
print("  longest raw pauses in 7,700 to 7,800 h:", ", ".join(f"{w[i]:,.3f} h ({dt[i] * 60:.1f} min)" for i in k))
g = flags.data_gaps(t_raw)
g = g[(g["gap_start"] > 7_000) & (g["gap_start"] < 9_000)]
print(f"  data gaps of 0.5 h or more in 7,000 to 9,000 h: {len(g)}" + (":\n" + g.round(3).to_string(index=False) if len(g) else ""))

print("6. The V rise between 7,000 and 9,800 h (13,600 h block, both techniques, 80 C; mV)")
d = blk[(blk["t"] > 6_800) & (blk["t"] < 9_800)].copy()
d["bin_h"] = (d["t"] // 200 * 200).astype(int)
b = d.groupby("bin_h").agg(n=("V", "size"), V=("V", "median"), resistance=("resistance", "median"),
                           catalyst_rest=("catalyst_rest", "median"), T=("T_used", "median"))
for col in ["V", "resistance", "catalyst_rest"]:
    b[col] = MV * b[col]
print("  medians per 200 h:\n" + b.round(1).to_string())
for lo, hi in [(7_230, 7_520), (9_100, 9_300)]:
    w = ck[(ck["t"] > lo) & (ck["t"] < hi)].copy()
    for col in ["V", "resistance", "catalyst_rest"]:
        w[col] = MV * w[col]
    print(f"  check-up means {lo:,} to {hi:,} h:\n" + w.round({"t": 1, "V": 1, "resistance": 1, "catalyst_rest": 1,
                                                                "T": 1}).to_string(index=False))
out, rss0, n = steps(7_000, 9_500, "V")
best = out.loc[out["rss"].idxmin()]
across = lambda x: out[(out["after_h"] < x) & (out["before_h"] > x)].iloc[0]  # the boundary that spans x
e, sp = across(7_742.0), across(8_039.206)
print(f"  V, 7,000 to 9,500 h ({n} check-ups): best step {best.after_h:,.1f} to {best.before_h:,.1f} h "
      f"{best.delta_mV:+.2f} mV (RSS {best.rss:.0f}; no step {rss0:.0f}); across 7,742 h "
      f"({e.after_h:,.1f} to {e.before_h:,.1f} h) {e.delta_mV:+.2f} mV (RSS {e.rss:.0f}); across 8,039.2 h "
      f"({sp.after_h:,.1f} to {sp.before_h:,.1f} h) {sp.delta_mV:+.2f} mV (RSS {sp.rss:.0f})")
