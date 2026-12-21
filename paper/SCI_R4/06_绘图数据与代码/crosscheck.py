from common import *
import m51
import m5,m5_ctm
z=load()
for (th,g),parts in rd('sensitivity',Z).groupby(['threshold_mph','separation_min']):
 a,sites=m51.catalogue(z,th,g)
 if (th,g)==(40,60):
  assert len(a)==105 and a.censored.sum()==16
  assert len(sites)==len(rd('crossings',Z))
 for r in parts.itertuples():
  v=a[~a.censored]
  if r.split!='all':v=v[v.split==r.split]
  for k,t in m51.describe(v).items():close(t,getattr(r,k),1e-5)
folder=U/'ctm';folder.mkdir(exist_ok=True)
m5.D=folder;m5.C=folder
exec((R/'scripts/m5_ctm.py').read_text('utf-8-sig'),{'__name__':'__main__'})
for n in ['ctm','ctm_units','scenarios','arrival']:
 pd.testing.assert_frame_equal(rd(n),rd(n,folder))
print('PASS scenarios and sensitivity')
(U/'D02_ctm_events.txt').write_text('PASS | 25 sensitivity rows, 105 candidates, 90 deterministic CTM runs, 60 test runs and 3846 pairs.')
