from common import *
from scipy.stats import theilslopes
import itertools
src=(R/'scripts/m6_verify.py').read_text('utf-8-sig')
exec(src[:src.index('pd.DataFrame(rows)')],globals_dict:={'__file__':str(R/'scripts/m6_verify.py')})
close(np.max(globals_dict['err']),0)
print('real',len(globals_dict['err']),max(globals_dict['err']),flush=True)
from m5 import run,offsets,split
z=load();a=target();tc,qc=split(1,'GW',2);n=len(tc)//2-5
par=offsets(z['speed'][tc[:n]+5],qc[:n,0])
b,_=run(z,a['t'],split(1,'GW',3)[1][:,0],1,5,par,arms,{m:int(m!='Base') for m in arms})
y=b['y'];v=b['v'];u=b['u'];valid=np.isfinite(y)
for r in rd('forced').itertuples():
 l=b[r.method];mask=(v>55)&(y<45)&(v-y>=15);sw=(l[1:]<45)!=(l[:-1]<45)
 cost=10*(y<l).sum()+(y>u).sum()+.5*(u-l)[valid].sum()/par[2]+.3*sw[valid[1:]].sum()
 close([cost/valid.sum(),(l< b['Base'])[valid].mean(),(u-l)[valid].mean(),(y<l).sum()/valid.sum(),(y>u).sum()/valid.sum()],[r.loss,r.changed,r.width,r.low,r.high],1e-8)
 for j,m in enumerate([valid,v>55,(v>=25)&(v<=55),mask]):
  row=read('groups').query('method==@r.method and group==@j').iloc[0]
  close([row.n,row.hit,row.switch],[(m&valid).sum(),(m&(l<=y)&(y<=u)).sum(),100*sw[valid[1:]].sum()/valid.sum()])
for name in ['real','ctm','forced']:
 d=rd(name);unit=rd(name+'_units')
 for (net,g,h),r in d.groupby(['net','g','h']):
  k=unit.query('net==@net and g==@g and h==@h');n=k[k.method=='Base'].n.values
  rand=np.random.default_rng(42)
  if net=='CTM':rand.choice([-1,1],(50000,60))
  ix=rand.integers(len(n),size=(2000,len(n)))
  for m,row in r.set_index('method').iterrows():
   data=k[k.method==m];s=data.sum(numeric_only=True)
   for key in ['covered','width','loss','low','high','changed','shift']:close(s[key]/s.n,row[key])
   close(s.hit/s.onset,row.onset_cov)
   for ref in ['Base','Speed']:
    diff=data.loss.values-k[k.method==ref].loss.values
    close([diff.sum()/n.sum(),*np.quantile(diff[ix].sum(1)/n[ix].sum(1),[.025,.975])],[row['d'+ref],row['lo'+ref],row['hi'+ref]])
    if m=='Full':
     f=np.random.default_rng(42).choice([-1,1],(50000,60)) if net=='CTM' else 2*((np.arange(16384)[:,None]>>np.arange(14))&1)-1
     add=int(net=='CTM');close((((abs((diff*f).sum(1))>=abs(diff.sum())-1e-10)).sum()+add)/(len(f)+add),row['p'+ref])
 idx=d.query("method=='Full' and net!='DL'");p=idx[['pBase','pSpeed']].values.flatten()
 close([min(1,max(t*(p>=t).sum() for t in p if t<=v)) for v in p],idx[['holmBase','holmSpeed']].values.flatten())
print('tests OK',flush=True)
for group,rows in read('events').groupby('group'):
 d=rd('windows');d=d if group=='All' else d[d.status==group]
 w=d.pivot(index='event',columns='method',values='loss');n=d[d.method=='Base'].n.values
 close([w.Base.sum()/n.sum(),w.Forced.sum()/n.sum(),*ci(w.Forced-w.Base,n)],rows[['base','forced','lo','hi']].values[0])
for r in read('chain').itertuples():
 j=abs(z['mileposts']-r.mp).argmin()
 sel=(z['end_local'][b['t']+5]>=np.datetime64('2023-10-16T05:28'))&(z['end_local'][b['t']+5]<=np.datetime64('2023-10-16T06:28'))
 y=b['y'][sel,j];l=b['Base'][sel,j];u=b['u'][sel,j]
 close([len(y),(u-l).mean(),(y<l).sum(),(y>u).sum(),np.mean((l<=y)&(y<=u))*100],[r.n,r.width,r.low,r.high,r.cov])
 if r.mp==63.6:
  for m in ['Base','Speed','Full']:close(read('case')[m],b[m][sel,j])
for r in rd('review').itertuples():
 s=a['r'];mask=np.argsort(np.argsort(-s,kind='stable'),kind='stable')<2
 def money(x):
  sel=valid&mask&(s>=x)
  return (.3*sel.sum()-r.accuracy*r.cost*(sel&(a['y']<a['Full'])).sum())/valid.sum()
 close([money(r.threshold),money(r.threshold)-money(0),np.mean((mask&(s>=r.threshold))[valid])],[r.vs_none,r.vs_fixed,r.rate])
for r in read('out').itertuples():
 k=rd('outages').query('method==@r.method and rate==@r.rate and seed==@r.seed')
 close([k.loss.sum()/k.n.sum(),100*k.low.sum()/k.n.sum()],[r.loss,r.low])
e=rd('arrival')
for r in rd('errors').itertuples():
 v=e[e.seed==r.seed]
 close([np.mean(abs(v.arrival-v.start-v[x])) for x in ['estimated','fixed']],[r.Physical,r.Constant])
for r in rd('events',Z).query("status=='upstream'").itertuples():
 c=rd('crossings',Z).query('event_id==@r.event_id and in_chain')
 close(-60*1.609344/theilslopes(c.relative_min,c.mp).slope,r.signed_kmh,1e-5)
assert rd('causality')[['q','bounds']].values.max()==0
assert rd('scenarios').residual.max()<1e-9
w=read('history');s=rd('stations',R/'paper/audit')
for r in w.itertuples():
 a=s[s.id==r.id];close([r.n,r.valid,r.zero_pct,r.p01,r.p05],[rd('summary',R/'paper/audit').iloc[r.id].n,a.vpr.count(),100*(a.vpr==0).sum()/a.vpr.count(),(a.p<.01).sum(),(a.p<.05).sum()])
print('events + costs + observations OK',flush=True)
for r in read('bounded').itertuples():
 z=np.load(H/f'raw_{r.site}_{r.h//5}_{models[labels.index(r.method)]}.npz')
 y=z['y'];m=z['m']>.5;v=z['c'];on=m&(v>55)&(y<45)&(v-y>=15)
 l=z['l'].clip(0,85);u=z['u'].clip(0,85);hit=(y>=l)&(y<=u);w=np.maximum(u-l,0)
 cost=(10*(y<l)[m].sum()+(y>u)[m].sum()+.5*w[m].sum(dtype=float)/max(float(z['w']),1)+.3*((l[1:]<45)!=(l[:-1]<45))[m[1:]].sum())/m.sum()
 close([w[m].mean(dtype=float),100*hit[on].mean(),100*hit[m].mean(),cost],[r.width,r.on,r.cov,r.loss],1e-6)
print('66 historical OK')
(U/'D02_recalculation.txt').write_text('PASS | 130 observed rows, 66 historical rows, 8 fixed arms, 8 CTM arms, 55 fronts, 30 windows, 35 arrival scenarios, 9 review settings, 60 outage rows. Max real loss discrepancy '+str(max(globals_dict['err'])))


