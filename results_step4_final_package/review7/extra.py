from base import *
import itertools
Z=pd.read_csv('summary.csv')
out=[]
for i,ds in enumerate([la,bay,w,w,ea]):
 h=60 if i==3 else 12
 if i<2:
  V=pd.read_csv(P/'data_external/METR_LA_PEMS_BAY'/(ds+'.csv'),index_col=0).values[-8064:].astype('f');V[V<=0]=np.nan
 else:
  f0=P/'results_step3_falsification/data_m1' if i==3 else P/'data_processed'
  ar=np.load(f0/f'tennessee_r3_{ds[10:]}_{1 if i==3 else 5}min.npz');V=np.where(ar['health_mask'],ar['speed'],np.nan).astype('f')
 A0=V[h:][(V[:-h]>=25)&(V[:-h]<=55)&np.isfinite(V[h:])]
 for width in [1,1.25,2.5,5]:
  counts=np.histogram(A0,np.arange(0,85.001,width))[0];centers=np.arange(len(counts))*width+width/2
  r=counts[(centers>=30)&(centers<45)].min()/np.sqrt(float(counts[(centers>=5)&(centers<30)].max())*counts[(centers>=45)&(centers<80)].max())
  if width==2.5:assert abs(r-Z.pooled[i])<1e-6
  out.append([ds,60//h,width,r])
s=pd.DataFrame(out,columns=['dataset','grid_min','bin_mph','VPR']);print(s.pivot(index=['dataset','grid_min'],columns='bin_mph',values='VPR'))
s.to_csv(Q/'Fig2_sensitivity.csv',index=False)
for ds in [w,ea]:
 x=np.load(f'raw_{ds}_12_{obs}.npz')['b'];v=np.load(f'raw_{ds}_12_{ac}.npz')['b'];d=x-v
 print(ds,np.mean(abs(np.array(list(itertools.product([-1,1],repeat=len(x))))@d)>=abs(d.sum())-1e-12))
for ds in [la,bay,w,ea]:
 print(ds,md(ds)[obs][sh],md(ds)[obs][wi]['val'])

