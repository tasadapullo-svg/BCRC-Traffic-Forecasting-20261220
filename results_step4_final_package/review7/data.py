from pathlib import Path
import numpy as np,pandas as pd,diptest,json
from scipy.stats import gaussian_kde
P=Path('../..'); S=P/'results_step3_falsification'
J=json.load(open(S/'m1_logs/m1_data_and_dip_audit.json'))['station_wise_bimodality']
def ratio(a):
 h=np.histogram(a,np.arange(0,86,2.5),density=True)[0]
 den=(max(max(h[2:12]),1e-9)*max(max(h[18:32]),1e-9))**.5
 return min(h[12:18])/den if den>1e-6 else np.nan
X=np.linspace(0,85,341);curves={'x':X};rows=[];summary=[]
for i,name in enumerate(['METR-LA_5min','PEMS-BAY_5min','Tennessee_I24_W_5min','Tennessee_I24_W_1min','Tennessee_I24_E_5min']):
 h=60 if i==3 else 12
 ref=J[name][f'h{h}_60min']
 if i<2:
  v=pd.read_csv(P/'data_external/METR_LA_PEMS_BAY'/(name.split('_')[0]+'.csv'),index_col=0).values[-8064:].astype('f')
  v[v<=0]=np.nan
 else:
  z=np.load((S/'data_m1' if i==3 else P/'data_processed')/('tennessee_r3_'+name[10:]+'.npz'),allow_pickle=True)
  v=np.where(z['health_mask']>0,z['speed'],np.nan).astype('f')
 ok=(v[:-h]>=25)&(v[:-h]<=55)&np.isfinite(v[h:]);a=v[h:][ok].astype(float)
 assert len(a)==ref['pooled_n'] and abs(ratio(a)-ref['pooled_valley']['valley_to_peak_ratio'])<1e-6
 curves[str(i)]=gaussian_kde(a,bw_method=3/a.std(ddof=1))(X)
 rec=[]
 for j in range(v.shape[1]):
  b=v[h:,j][ok[:,j]].astype(float)
  if len(b)<30:continue
  stat,p=diptest.diptest(b,boot_pval=True,n_boot=2000,seed=1000*i+j+1,n_threads=2)
  mp=round(z['mileposts'][j],1) if i>1 else j
  rec.append([i,j,mp,len(b),ratio(b),stat,p])
  if i==2 and mp in [63.6,56.3,53.6,47.0]:curves[str(mp)]=gaussian_kde(b,bw_method=3/b.std(ddof=1))(X)
 rows.extend(rec);r=np.array(rec);assert len(r)==ref['stations_tested_ge30']
 summary.append([i,len(a),len(r),v.shape[1],ratio(a),np.nanmedian(r[:,4]),sum(r[:,-1]<.05),sum(r[:,-1]<.01),ref['station_sig_p05_count'],ref['station_sig_p01_count']]);print(summary[-1])
pd.DataFrame(rows,columns='id station mp n vpr dip p'.split()).to_csv('stations.csv',index=False)
pd.DataFrame(summary,columns='id n tested total pooled median p05 p01 old05 old01'.split()).to_csv('summary.csv',index=False)
pd.DataFrame(curves).to_csv('kde.csv',index=False)
