"""Step 4d analysis: the catalyst-part noise from about loop 89. Questions (a) waits before EIS, (b) a Tafel line
on the mean of the three cycles of each check-up, (c) stability of catalyst + rest.

Run from the project root, after steps 1 to 4d part 1:  python analysis/step4d_catalyst_noise.py
Read-only: prints the numbers in DECISIONS.md (Data notes, step 4d). Clean window, curves without event flags,
differences between consecutive loops of the same technique and cycle. "late" = loop 89 or later.
"""
import numpy as np
import pandas as pd

from pemwe import config, split
pd.set_option("display.width", 200)
r = pd.read_parquet(config.CHECKUP_PARQUET)
c = pd.read_parquet(config.CURVES_T_PARQUET)
C = ["tech", "loop", "cyc"]
okc = c[(c.reason == "ok") & c.clean & ~c.event_overlap & ~c.first_after_event][C + ["t", "V", "resistance", "catalyst", "rest", "tafel_mV_dec", "r2"]]
print("loop 89 starts at about", round(c[c.loop == 89].t.min(), 0), "h")
low = r[r.i_set <= 0.1 + 1e-9].merge(okc[C], on=C)
low["late"] = low.loop >= 89

# ---- a1: waits over time at the low steps
print("\n(a1) wait before the EIS at the 10 low steps (s):")
w = low.groupby(pd.cut(low.loop, [-1, 44, 88, 130, 180, 280]), observed=True)["wait_s"]
print(pd.DataFrame({"median": w.median(), "p90": w.quantile(.9), "share>60s": w.apply(lambda s: (s > 60).mean())}).round(2).to_string())
print("median wait by low step, loops < 89 vs >= 89:")
print(low.groupby(["i_set", "late"])["wait_s"].median().unstack().round(1).T.to_string())

# ---- the series of differences between consecutive loops (same tech, cyc)
def diffs(df, cols):
    p = df.assign(loop=df.loop + 1)
    m = df.merge(p, on=C, suffixes=("", "_p"))
    return pd.concat([m[C + ["t"]], pd.DataFrame({k: m[k] - m[k + "_p"] for k in cols})], axis=1)

# per-curve wait features at the low steps: wait at each low step (wide)
W = low.pivot_table(index=C, columns="step", values="wait_s")
W.columns = [f"w{s}" for s in W.columns]
cw = okc.merge(W.reset_index(), on=C)
cw["w_sum"] = cw[[f"w{s}" for s in range(0, 20, 2)]].sum(axis=1)
d = diffs(cw, ["catalyst", "rest", "tafel_mV_dec", "V", "resistance", "w_sum"] + [f"w{s}" for s in range(0, 20, 2)])
late = d[d.loop >= 90]
print(f"\n(a2) loop-to-loop changes, loops >= 90 ({len(late)} pairs): corr(d catalyst, d total low-step wait) = "
      f"{np.corrcoef(late.catalyst, late.w_sum)[0, 1]:+.3f}")
X = np.c_[np.ones(len(late)), late[[f"w{s}" for s in range(0, 20, 2)]].to_numpy() / 60]
y = 1000 * late.catalyst.to_numpy()
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
res = y - X @ beta
print(f"     the 10 low-step waits together explain R2 = {1 - res.var() / y.var():.3f} of the d catalyst variance"
      f" (sd {y.std():.2f} mV -> {res.std():.2f} mV)")
print("     effect per minute of wait, by low step (mV of catalyst part):", dict(zip(range(0, 20, 2), beta[1:].round(2))))

# ---- a3: does a long wait shift the NEXT low-step voltage? residual of each low step from its curve's Tafel line
low = low.merge(c[C + ["a", "b"]], on=C)
low["resid_mV"] = 1000 * (low.V - low.i * low.HFR / 1000 - config.E_REV_V - (low.a + low.b * np.log10(low.i)))
prev_wait = r[["tech", "loop", "cyc", "step", "wait_s"]].assign(step=lambda x: x.step + 2).rename(columns={"wait_s": "wait_before_s"})
low = low.merge(prev_wait, on=C + ["step"], how="left")
q = low[low.step > 0].copy()
q["long"] = pd.cut(q.wait_before_s, [-1, 30, 60, 300, 1e9], labels=["<30 s", "30-60 s", "1-5 min", ">5 min"])
print("\n(a3) low-step residual from its own Tafel line (mV), by the wait at the step before (steps 2 to 18):")
print(q.groupby(["late", "long"], observed=True)["resid_mV"].agg(["size", "median", "std"]).round(2).to_string())

# ---- which low steps drive the Tafel jumps? std of the loop-to-loop change of each low step's residual
q2 = low[["tech", "loop", "cyc", "step", "resid_mV", "late"]]
dd = q2.merge(q2.assign(loop=q2.loop + 1), on=["tech", "loop", "cyc", "step"], suffixes=("", "_p"))
dd["d_resid"] = dd.resid_mV - dd.resid_mV_p
print("\nstd of loop-to-loop change of each low step's catalyst voltage (mV), V - iR - 1.18 (no fit):")
y_low = low.assign(y_mV=1000 * (low.V - low.i * low.HFR / 1000 - config.E_REV_V))[["tech", "loop", "cyc", "step", "y_mV", "late", "i_set"]]
dy = y_low.merge(y_low.assign(loop=y_low.loop + 1), on=["tech", "loop", "cyc", "step"], suffixes=("", "_p"))
dy["d"] = dy.y_mV - dy.y_mV_p
print(dy.groupby(["i_set", "late"])["d"].std().unstack().round(2).T.to_string())

# ---- b: Tafel line on the mean of the three cycles of each check-up
lowall = r[r.i_set <= 0.1 + 1e-9].merge(okc[C], on=C)
full3 = lowall.groupby(["tech", "loop"]).cyc.nunique()
keep = full3[full3 == 3].index
lw = lowall.set_index(["tech", "loop"]).loc[keep].reset_index()
lw["y"] = lw.V - lw.i * lw.HFR / 1000 - config.E_REV_V
lw["x"] = np.log10(lw.i)
m = lw.groupby(["tech", "loop", "step"])[["x", "y"]].mean().reset_index()
def fit(g):
    b, a = np.polyfit(g.x, g.y, 1); return pd.Series({"a3": a, "b3": b})
f3 = m.groupby(["tech", "loop"]).apply(fit).reset_index()
cb = okc.merge(f3, on=["tech", "loop"]).merge(c[C + ["i"]], on=C)
cb["catalyst3"] = cb.a3 + cb.b3 * np.log10(cb.i)
cb["rest3"] = cb.V - 1.18 - cb.resistance - cb.catalyst3
cb["cr"] = cb.catalyst + cb.rest
d3 = diffs(cb, ["catalyst", "catalyst3", "rest", "rest3", "cr", "V", "resistance"])
d3["period"] = pd.cut(d3.t, [0, 2500, 5000, 7500, 10000, 13600])
print("\n(b, c) std of loop-to-loop differences (mV), same tech and cycle, clean window, no event flags:")
print(d3.groupby("period", observed=True)[["catalyst", "catalyst3", "rest", "rest3", "cr", "V", "resistance"]].std().mul(1000).round(2)
      .rename(columns={"catalyst": "cat (per curve)", "catalyst3": "cat (3-cycle fit)", "rest3": "rest (3-cycle)", "cr": "cat+rest"}).to_string())
# are the jumps shared by the three cycles of a check-up?
piv = d.pivot_table(index=["tech", "loop"], columns="cyc", values="catalyst")
piv = piv[piv.index.get_level_values("loop") >= 90].dropna()
print("\ncorrelation of d catalyst between cycles of the same check-up (loops >= 90):")
print(piv.corr().round(2).to_string())
# lag-1 autocorrelation of d catalyst (about -0.5 if the jumps are noise around a level)
ac = d.sort_values(C).groupby(["tech", "cyc"]).catalyst.apply(lambda s: s.autocorr())
print("lag-1 autocorrelation of d catalyst by (tech, cyc):", ac.round(2).to_dict())
