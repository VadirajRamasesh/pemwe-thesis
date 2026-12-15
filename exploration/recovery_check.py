# Check: is the check-up after start-stop (tech 5) lower than the one after stress (tech 3)
# in the same loop, once temperature differences are accounted for? And does the gap change with age?
import pandas as pd, numpy as np
p = pd.read_csv('/home/claude/data/pol_points.csv')
e = pd.read_csv('/home/claude/data/eis_hfr.csv')
TMAX = 13600

def paired(i_set):
    d = p[(np.isclose(p.i_set, i_set)) & (p.t < TMAX)]
    a = d[d.tech == 3][['loop','cyc','t','V','T']]
    b = d[d.tech == 5][['loop','cyc','V','T']]
    m = a.merge(b, on=['loop','cyc'], suffixes=('3','5'))
    m['dV'] = (m.V5 - m.V3) * 1000   # mV
    m['dT'] = m.T5 - m.T3
    return m

def fit(m):
    X = np.c_[np.ones(len(m)), m.dT]
    coef, *_ = np.linalg.lstsq(X, m.dV, rcond=None)
    res = m.dV - X @ coef
    s2 = (res**2).sum() / (len(m) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return coef, se

for i_set in [3.0, 1.0, 0.1, 0.02]:
    m = paired(i_set)
    c, se = fit(m)
    print(f"\n=== {i_set} A/cm2: n pairs={len(m)}, loops={m.loop.nunique()}")
    print(f"raw gap (median) {m.dV.median():+.2f} mV; median dT {m.dT.median():+.2f} K")
    print(f"temp-corrected gap (intercept) {c[0]:+.2f} ± {se[0]:.2f} mV; temp slope {c[1]:+.2f} mV/K")
    m['dVc'] = m.dV - c[1] * m.dT
    m['age'] = pd.cut(m.t, [0, 1000, 2000, 5000, 9000, TMAX])
    print(m.groupby(['age'], observed=True).agg(n=('dVc','size'), gap_corr=('dVc','median'), raw=('dV','median'), dT=('dT','median')).round(2).to_string())
    if i_set == 3.0:
        print("by curve within check-up (cyc 0 = first curve):")
        print(m.groupby('cyc').agg(gap_corr=('dVc','median')).round(2).to_string())
        m3 = m

# HFR at 3 A/cm2: does the membrane/contact resistance differ between the two check-ups?
h = e[(np.isclose(e.i_set, 3.0)) & (e.t < TMAX)][['tech','loop','cyc','t','HFR_mohmcm2']].dropna()
ha = h[h.tech==3].merge(h[h.tech==5], on=['loop','cyc'], suffixes=('3','5'))
ha['dH'] = ha.HFR_mohmcm25 - ha.HFR_mohmcm23
print(f"\nHFR gap at 3 A/cm2 (tech5 - tech3): median {ha.dH.median():+.2f} mOhm cm2 "
      f"-> ohmic voltage {ha.dH.median()*3:+.2f} mV; n={len(ha)}")
ha['age'] = pd.cut(ha.t3, [0, 1000, 2000, 5000, 9000, TMAX])
print(ha.groupby('age', observed=True).dH.median().round(2).to_string())
