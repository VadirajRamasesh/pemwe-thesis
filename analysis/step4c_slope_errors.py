"""Step 4c analysis: how much the standard error of the temperature slopes depends on how the pairs are grouped.

Run from the project root, after steps 1 to 4c:  python analysis/step4c_slope_errors.py
Read-only: prints numbers for DECISIONS.md (step 4c). It uses the same loop pairs as pemwe.temperature.

For each cut-off and part: the slope (least squares with an intercept) and three standard errors:
- naive: every pair independent;
- clustered by loop (what pemwe.temperature uses): the six curves of one loop share its temperature;
- clustered by blocks of 10 loops: also allows neighbouring pairs (which share a loop) to be related.
Also for technique 3, cycle 2 alone (one pair per loop).
"""
import numpy as np
import pandas as pd

from pemwe import config, temperature


def slope_and_errors(x, y, loop):
    xm = x - x.mean()
    sxx = np.sum(xm * xm)
    b = np.sum(xm * y) / sxx
    e = y - (y.mean() - b * x.mean()) - b * x
    naive = np.sqrt(np.sum(e * e) / (len(x) - 2) / sxx)

    def clustered(groups):
        score = pd.Series(xm * e).groupby(groups).sum()
        g = len(score)
        return np.sqrt(g / (g - 1) * np.sum(score ** 2)) / sxx if g > 1 else np.nan

    return b, naive, clustered(loop), clustered(loop // 10)


c = pd.read_parquet(config.CURVES_T_PARQUET)
for cut in config.CUTOFFS_H + [config.T_CLEAN_MAX_H]:
    pairs = temperature.loop_pairs(c, cut)
    for label, d in [("all six curve types", pairs), ("technique 3, cycle 2", pairs[(pairs["tech"] == 3) & (pairs["cyc"] == 2)])]:
        print(f"cut-off {cut:,} h, {label}: {len(d)} pairs, {d['loop'].nunique()} loops")
        for part in temperature.PARTS:
            scale = 1 if part == "HFR" else 1000
            b, naive, by_loop, by_block = slope_and_errors(d["T_used"].to_numpy(), scale * d[part].to_numpy(), d["loop"].to_numpy())
            print(f"   d{part}/dT {b:+.3f}   se naive {naive:.3f}   by loop {by_loop:.3f}   by 10 loops {by_block:.3f}")
