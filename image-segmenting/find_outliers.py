"""
find_outliers.py -- flags suspicious measurements within each tier, so you can
inspect (and likely exclude/re-shoot) the specific images dragging down
separation -- rather than blaming the whole tier or the channel.

Usage: python3 find_outliers.py measurements.csv concentrations.csv
"""
import sys
import numpy as np
import pandas as pd

mcsv, ccsv = sys.argv[1], sys.argv[2]
m = pd.read_csv(mcsv); c = pd.read_csv(ccsv)
m['key']=m['image'].astype(str).str.strip(); c['key']=c['image'].astype(str).str.strip()
df = m.merge(c[['key','concentration_molar']], on='key', how='inner')
df['molar']=pd.to_numeric(df['concentration_molar'],errors='coerce')
df=df.dropna(subset=['molar','a'])
df['tier']=np.where(df.molar==0,'negative',np.where(df.molar>=1e-7,'high','low'))

print("Flagging tubes whose a* is far from their own tier's median (>2x the tier's IQR):\n")
for t in ['negative','low','high']:
    sub = df[df.tier==t].copy()
    med = sub['a'].median()
    q1,q3 = sub['a'].quantile([0.25,0.75])
    iqr = q3-q1
    lo, hi = med - 2*iqr, med + 2*iqr
    flagged = sub[(sub['a']<lo)|(sub['a']>hi)].sort_values('a')
    print(f"=== {t} (n={len(sub)}, median a*={med:.2f}, IQR={iqr:.2f}) ===")
    if len(flagged)==0:
        print("  none flagged")
    else:
        cols = ['key','a']
        if 'roi_px' in df.columns: cols.append('roi_px')
        if 'reliable' in df.columns: cols.append('reliable')
        print(flagged[cols].to_string(index=False))
    print()