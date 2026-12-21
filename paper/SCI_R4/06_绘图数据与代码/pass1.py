from common import *
out=[]
for line in (A/'SHA256SUMS').read_text().splitlines():
 h,n=line.split('  ');assert sha(R/n)==h,n
for g in [1,5]:
 z=load(g);assert z['speed'].shape==(49*1440//g,50)
 assert np.all(np.diff(z['mileposts'])>0)
 for j,k in enumerate(['train','validation','calibration','test']):
  m=z['split']==j
  s=rd('station_quality',Z).query('grid_min==@g and split==@k').sort_values('mp')
  close(s.mp,z['mileposts'],.0001)
  for a,b in [('speed_mask','speed_n'),('full_mask','full_n')]:close(s[b],z[a][m].sum(0))
  e=rd('events',Z).query('split==@k')
  out.append([g,k,m.sum()*g//1440,m.sum()*50,s.speed_n.sum(),s.full_n.sum(),len(e),(e.status=='upstream').sum()])
 for name in ['GW','DL']:
  for h in [5,10,15,30,60]:
   a=np.load(N/f'{name}{g}h{h}.npz');t=a['t']
   assert np.array_equal(t,np.flatnonzero(z['split']==3)[11:-60//g])
   close(a['y'],z['speed'][t+h//g]);close(a['v'],z['speed'][t])
   assert np.isfinite(a['y']).sum()==rd('real').query('net==@name and g==@g and h==@h').N.unique().item()
store(pd.DataFrame(out,columns='g split days slots speed full events fronts'.split()),'sample')
s=rd('stations',R/'paper/audit');old=pd.read_csv(next(B.glob('T1*')))
for r in old.itertuples():
 b=s[s.id==r.id]
 print(r.series,len(b),b.p.notna().sum(),(b.p<.05).sum(),(b.p<.01).sum())
 close([b.vpr.count(),(b.vpr==0).sum(),b.vpr.median(),(b.p<.05).sum(),(b.p<.01).sum()],[r.valid,r.zero,r.median,r.p05,r.p01])
store(old,'history')
assert sha(B/'Fig2_SCI.png')==rd('files',B).iloc[1].sha256
shutil.copy2(B/'Fig2_SCI.png',F/'Fig2.png');shutil.copy2(B/'Fig2.pdf',V/'Fig2.pdf')
rows=[]
for site in ds:
 for h in [3,6,12]:
  v=[];rr=[]
  for m,label in zip(models,labels):
   a=np.load(H/f'raw_{site}_{h}_{m}.npz')
   y,mask,vc,l,u=[a[k] for k in 'ymclu'];mask=mask>.5
   rawl,rawu=l,u
   l=l.clip(0,85);u=u.clip(0,85)
   if m==models[0]:ref=(l,u)
   if m==models[1]:close(l[mask],ref[0][mask]);close(u[mask],ref[1][mask])
   on=mask&(vc>55)&(y<45)&(vc-y>=15)
   w=np.maximum(u-l,0)
   cost=10.*(y<l)+(y>u)+.5*w/max(float(a['w']),1)+.3*np.abs(np.diff((l<45).astype(int),axis=0,prepend=(l[:1]<45).astype(int)))
   row=dict(site=site,h=h*5,method=label,n=mask.sum(),onset=on.sum(),neg=((rawl<0)&mask).sum(),over=((rawu>85)&mask).sum())
   for k,x,b in [('width',w,mask),('on',100.*((y>=l)&(y<=u)),on),('cov',100.*((y>=l)&(y<=u)),mask),('loss',cost,mask)]:
    ix=np.arange(0,len(x),288);num=np.add.reduceat(np.where(b,x,0).sum(1,dtype=float),ix);den=np.add.reduceat(b.sum(1),ix)
    row[k]=num.sum()/den.sum();row[k+'L'],row[k+'U']=ci(num,den)
   v.append(num);rr.append(row)
  flips=np.random.default_rng(42).choice([-1,1],size=(50000,len(num)))
  for row,q in zip(rr,v):
   diff=q-v[0];row['p']=(1+(abs(flips@diff)>=abs(diff.sum())-1e-9).sum())/50001
  for row,p in zip(rr[2:],holm([r['p'] for r in rr[2:]])):row['adj']=p
  rows+=rr
  print(site,h,flush=True)
store(pd.DataFrame(rows),'bounded')
files=[*A.glob('*.csv'),*Z.glob('*.csv'),*Z.glob('*.npz'),*B.glob('*.csv'),*H.glob('raw_METR*.npz'),*H.glob('raw_PEMS*.npz'),*N.glob('*.npz'),*(R/'paper/audit').glob('*.csv'),B/'Fig2.pdf',B/'Fig2_SCI.png']
pd.DataFrame([[str(p.relative_to(R)),sha(p)] for p in files],columns=['source','sha256']).to_csv(U/'D01_sources.csv',index=False)
print(len(files))
