from common import *
from m5 import shifts
from scipy.stats import theilslopes
a=target();z=load();t=a['t'];v=a['v'];y=a['y'];u=a['u'];ok=np.isfinite(y);day=t//1440-t[0]//1440
s=shifts(z,t,1,5,a['Base'],arms)
d={m:np.maximum(0,a['Base']-np.minimum(s[m],24)) for m in arms}
close(d['Full'],a['Forced'])
def counts(x):return np.bincount(day,weights=x.sum(1))
rows=[]
for m,l in d.items():
 hit=(l<=y)&(y<=u)
 for j,mask in enumerate([ok,v>55,(v>=25)&(v<=55),(v>55)&(y<45)&(v-y>=15)]):
  n=counts(mask&ok);k=counts(mask&hit)
  rows.append([m,j,int(n.sum()),int(k.sum()),100*k.sum()/n.sum(),*ci(k*100,n),np.sum(np.diff(l<45,axis=0)&ok[1:])/ok.sum()*100])
store(pd.DataFrame(rows,columns='method group n hit cov lo hi switch'.split()),'groups')
mp=z['mileposts'];j=abs(mp-63.6).argmin()
x=(z['end_local'][t+5]-np.datetime64('2023-10-16T05:58'))/np.timedelta64(1,'m')
ix=abs(x)<=30
case=pd.DataFrame(dict(x=x[ix],y=y[ix,j],u=u[ix,j],**{m:b[ix,j] for m,b in d.items()}))
store(case,'case')
print(case[['y','Base','Speed','Full']].iloc[20:36],flush=True)
rows=[]
for m in arms:
 b=case.dropna(subset=['y']);l=b[m];rows.append([m,len(b),(b.u-l).mean(),sum(b.y<l),sum(b.y>b.u),100*b.y.between(l,b.u).mean()])
store(pd.DataFrame(rows,columns='method n width low high cov'.split()),'window')
df=rd('windows');rr=[]
for group,b in [('All',df),*df.groupby('status')]:
 p=b.groupby('method').sum(numeric_only=True)
 rr.append([group,b.event.nunique(),int(p.loc['Base','n']),*(p.loss/p.n)[['Base','Forced']].values])
store(pd.DataFrame(rr,columns=['group','events','N','base','forced']).merge(rd('event_summary').query("arm=='Forced'"),on=['group','events','N']),'events')
b=rd('outages').groupby(['rate','seed','method']).sum(numeric_only=True)
store(pd.DataFrame(dict(loss=b.loss/b.n,low=b.low/b.n*100)).reset_index(),'out')
r=rd('real_units');rr=[]
for key,b in r.groupby(['net','g','h','method']):
 rr.append([*key,b.loss.sum()/b.n.sum(),*ci(b.loss.values,b.n.values)])
store(pd.DataFrame(rr,columns='net g h method loss lo hi'.split()),'backbone')
a=rd('crossings',Z).query('event_id==69 and in_chain')
slope=theilslopes(a.relative_min,a.mp).slope
inter=np.median(a.relative_min-slope*a.mp)
close(-60*1.609344/slope,-16.114756,1e-5)
rows=[]
for p in a.mp:
 j=abs(mp-p).argmin()
 yy=y[ix,j];ll=d['Base'][ix,j];uu=u[ix,j]
 rows.append([p,np.isfinite(yy).sum(),np.nanmean((uu-ll)[np.isfinite(yy)]),sum(yy<ll),sum(yy>uu),100*sum((yy>=ll)&(yy<=uu))/np.isfinite(yy).sum()])
store(pd.DataFrame(rows,columns='mp n width low high cov'.split()),'chain')
print('front',slope,inter,-60/slope*1.609344)
q=z['volume']*60.;v=z['speed'];k=q/np.maximum(v*1.609344,5)
ok=z['full_mask']&(v>4)&(v<=85)&(q>120)&(q<=6500)&(k>1)&(k<=220)
q=q[ok];k=k[ok];v=v[ok]*1.609344
aa=(v>=80)&(v<=100);lo,hi=np.percentile(q[aa],[65,85]);aa&=(q>=lo)&(q<=hi);bb=(v>=10)&(v<=24)&(k>=125)
states=np.array([[np.median(k[i]),np.median(q[i])] for i in [aa,bb]])
print(len(k),states)
np.savez_compressed(C/'flow.npz',q=q,k=k,states=states)


