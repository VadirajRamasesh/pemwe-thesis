import pandas as pd, numpy as np, time
t0=time.time()
df = pd.read_parquet('ec.parquet')
pc = df[df.tech.isin([3,5])]
I_SET = [0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,1.2,1.4,1.6,1.8,2,2.2,2.4,2.6,2.8,3]
# --- polarization points: CstC steps (even), last 10 s
cc = pc[(pc.step%2==0)&(pc.f==0)].copy()
tmax = cc.groupby(['tech','loop','cyc','step']).t.transform('max')
tail = cc[cc.t >= tmax - 10/3600]
pol = tail.groupby(['tech','loop','cyc','step']).agg(t=('t','mean'), i=('i','mean'), V=('V','mean'), T=('T','median'), n=('t','size')).reset_index()
full = cc.groupby(['tech','loop','cyc','step']).agg(n_all=('t','size'), V_sd=('V','std')).reset_index()
pol = pol.merge(full, on=['tech','loop','cyc','step'])
pol['i_set'] = pol.step.map(lambda s: I_SET[s//2] if s//2 < 30 else np.nan)
pol.to_csv('pol_points.csv', index=False)
print('pol', pol.shape, time.time()-t0)
# --- EIS: HFR from zero crossing of -Im(Z) (high f side)
ez = pc[(pc.step%2==1)&(pc.f>0)][['tech','loop','cyc','step','t','f','ReZ','ImZ','i','T']]
ez = ez.sort_values(['tech','loop','cyc','step','f'], ascending=[True,True,True,True,False])
keys = ez[['tech','loop','cyc','step']].to_numpy()
f = ez.f.to_numpy(); re = ez.ReZ.to_numpy(); im = ez.ImZ.to_numpy(); tt=ez.t.to_numpy(); ii=ez.i.to_numpy()
# group boundaries
chg = np.r_[True, (keys[1:]!=keys[:-1]).any(1)]
starts = np.flatnonzero(chg); ends = np.r_[starts[1:], len(f)]
rows=[]
for s,e in zip(starts,ends):
    fr, r, m = f[s:e], re[s:e], im[s:e]
    ok = r>0
    fr,r,m = fr[ok],r[ok],m[ok]
    hfr=np.nan; fx=np.nan
    if len(fr)>=4:
        # first index where -ImZ >= 0 going from high to low f
        idx = np.flatnonzero(m>=0)
        if len(idx) and idx[0]>0:
            k=idx[0]; m0,m1=m[k-1],m[k]; w = -m0/(m1-m0)
            hfr = r[k-1]+w*(r[k]-r[k-1]); fx = fr[k-1]+w*(fr[k]-fr[k-1])
        lf_re = r[-1]; fmin=fr[-1]
    else:
        lf_re=np.nan; fmin=np.nan
    rows.append((*keys[s], tt[s:e].mean(), np.median(ii[s:e]), hfr, fx, lf_re, fmin, len(fr)))
eis = pd.DataFrame(rows, columns=['tech','loop','cyc','step','t','i','HFR_ohm','f_cross','ReZ_lowf','f_min','npts'])
eis['i_set'] = eis.step.map(lambda s: I_SET[s//2])
eis['HFR_mohmcm2'] = eis.HFR_ohm*4*1000
eis.to_csv('eis_hfr.csv', index=False)
print('eis', eis.shape, eis.HFR_ohm.isna().mean(), time.time()-t0)
