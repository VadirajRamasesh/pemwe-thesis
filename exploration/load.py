import pandas as pd, numpy as np, sys
src = sys.argv[1]
cols = ['t','i','V','f','ReZ','ImZ','T','tech','loop','cyc','step']
dt = {'t':'float64','i':'float32','V':'float32','f':'float32','ReZ':'float32','ImZ':'float32','T':'float32',
      'tech':'int8','loop':'int16','cyc':'int16','step':'int16'}
df = pd.read_csv(src, names=cols, header=0, dtype=dt, engine='c')
df.to_parquet('ec.parquet')
print(df.shape); print(df.dtypes)
print(df.describe().T)
print(df.tech.value_counts().sort_index())
print('loops', df.loop.min(), df.loop.max(), df.loop.nunique())
print('t range', df.t.min(), df.t.max())
