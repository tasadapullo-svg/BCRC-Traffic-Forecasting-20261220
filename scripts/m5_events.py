from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1]
D=R/'results_m5'
df=pd.read_csv(D/'windows.csv')
rows=[]
for group,b in [('All',df),*df.groupby('status')]:
    losses=b.pivot(index='event',columns='method',values='loss')
    n=b[b.method=='Base'].sort_values('event').n.values
    ix=np.random.default_rng(42).integers(len(n),size=(2000,len(n)))
    for m in ['Full','Speed','Forced']:
        d=(losses[m]-losses.Base).values
        lo,hi=np.quantile(d[ix].sum(1)/n[ix].sum(1),[.025,.975])
        rows.append(dict(group=group,arm=m,events=len(n),N=n.sum(),delta=d.sum()/n.sum(),lo=lo,hi=hi))
pd.DataFrame(rows).to_csv(D/'event_summary.csv',index=False)
