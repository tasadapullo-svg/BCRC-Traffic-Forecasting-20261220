from base import *
import shutil,hashlib,xml.etree.ElementTree as ET
from PIL import Image
S=P/'results_step3_falsification'
ref=json.load(open(S/'m1_logs/m1_data_and_dip_audit.json'))['station_wise_bimodality']
q=pd.read_csv('summary.csv');z=pd.read_csv('stations.csv')
for i,ds in enumerate([la,bay,w,w,ea]):
 recd=ref[ds+('_1min' if i==3 else '_5min')]['h60_60min' if i==3 else 'h12_60min']
 s=z[z.id==i];row=q.iloc[i]
 assert len(s)==row.tested and (s.p<.05).sum()==row.p05 and (s.p<.01).sum()==row.p01
 assert abs(s.vpr.median()-recd['station_median_valley_to_peak_ratio'])<.0001 and row.n==recd['pooled_n']
 if i==3:continue
 if i<2:
  data=pd.read_csv(P/'data_external/METR_LA_PEMS_BAY'/(ds+'.csv'),index_col=0).values.astype('f')
  good=np.isfinite(data)&(data>0)
 else:
  npz=np.load(P/'data_processed'/('tennessee_r3_'+ds[10:]+'_5min.npz'));data=npz['speed'];good=(npz['health_mask']>0)&np.isfinite(data)
 for h in ([3,6,12] if i<2 else [12]):
  file=np.load(f'raw_{ds}_{h}_{obs}.npz');idx=file['t']+h;mask=file['m']>0
  assert np.array_equal(mask,good[idx]) and np.allclose(file['y'][mask],data[idx][mask])
  print(ds,h,np.nanmax(abs(file['c']-data[file['t']])),np.unique(file['c'][~good[file['t']]])[:3]);assert np.allclose(file['c'][good[file['t']]],data[file['t']][good[file['t']]])
  assert file['m'].shape[1]==row.total
  if h==12 and ds!=ea:
   for cost in [5,10,20]:
    l,u,y=[file[k] for k in 'luy'];alert=l<45
    base=((y<l)*float(cost)+(y>u)+.5*np.maximum(u-l,0)/file['w']+.3*np.abs(np.diff(alert.astype(int),axis=0,prepend=alert[:1].astype(int))))[mask].mean()
    for rho in [75,85,95]:
     r=c['roi_sweep_3x3'][ds][f'cFN{cost}_rho{rho}']
     assert r['human_budget_util']==0 and r['delta_vs_Abl4']==0 and abs(base-r['Obs_Aware_L_eng'])<.00011
     assert abs(r['Obs_Aware_L_eng']-r['Abl5_Top5_L_eng']-r['delta_vs_Abl5'])<1e-8 and r['delta_vs_Abl5']<0
print('source, denominators, 27 economic scenarios OK')
assert json.load(open('dl.json'))[4]==e
assert [i['target'] for i in sentinel if not i['PASS_ZERO_LEAKAGE']]==[w+'_QuantileDLinear']
assert json.load(open('control.json'))[5][0]['PASS_ZERO_LEAKAGE']
seeds=[]
for ds in [la,w]:
 for r in [0.,.1,.2,.4]:
  for m,arr in json.load(open(f'seed_{ds}_12_{r}.json')).items():
   vs=np.array([row[loss] for row in arr]);rr=d['autofail_stress_3seeds'][ds]['h12_60min'][f'drop_{int(100*r)}pct'][m][loss]
   assert len(vs)==3 and abs(rr['mean']-vs.mean())<.00006 and abs(rr['std']-vs.std())<.00006
   seeds.extend([[ds,r,m,k,v] for k,v in zip([42,123,2026],vs)])
pd.DataFrame(seeds,columns=['dataset','dropout','method','seed','loss']).to_csv(Q/'Fig6_seeds.csv',index=False)
pd.DataFrame([{'dataset':ds,'scenario':k,**r} for ds,dct in c['roi_sweep_3x3'].items() for k,r in dct.items()]).to_csv(Q/'Fig6_economics.csv',index=False)
lat={}
for file in Path('.').glob('bench_*.npz'):
 z=np.load(file);name=file.stem[6:];assert len(z['ms'])==100 and len(z['mem'])==5
 lat[name]=z['ms'];lat[name+'_MiB']=np.r_[z['mem'],np.full(95,np.nan)]
pd.DataFrame(lat).to_csv(Q/'Fig7_bench.csv',index=False)
for f in ['summary','kde','stations']:shutil.copyfile(f+'.csv',Q/('Fig2_'+f+'.csv'))
d0=pd.read_csv(Q/'Fig4_event.csv')
assert len(d0)==36 and np.array_equal(d0.shock,(d0.current>55)&(d0.target<45)&((d0.current-d0.target)>=15))
assert np.flatnonzero(d0.shock)[0]==12
h=pd.read_csv(Q/'Fig5_front.csv')
slopes=[(h.MP[j]-h.MP[i])/(h.min_from_0630[j]-h.min_from_0630[i]) for i in range(7) for j in range(i+1,7)]
assert round(np.median(slopes)*1.60934*60,2)==5.36
assert len(pd.read_csv(Q/'metrics.csv'))==404 and Path('problems.txt').read_text()=='[]'
print('seed summaries, case, slope and sentinel checks OK')
figs=[]
for i in range(1,8):
 file=O/f'Fig{i}_SCI.png';im=Image.open(file);im.load()
 assert im.width==4134 and abs(im.info['dpi'][0]-600)<.01 and ('A' not in im.getbands() or im.getextrema()[3]==(255,255))
 rgb=np.asarray(im)[:,:,:3]; assert (rgb[[0,-1]]==255).all() and (rgb[:,[0,-1]]==255).all()
 ET.parse(Q/f'Fig{i}.svg');assert (Q/f'Fig{i}.pdf').read_bytes().startswith(b'%PDF')
 figs.append([file.name,*im.size,600,hashlib.sha256(file.read_bytes()).hexdigest()])
print('7 PNG + PDF + SVG OK')
pd.DataFrame(figs,columns='file width height dpi sha256'.split()).to_csv(Q/'files.csv',index=False)
json.dump({'calibration':a,'trigger':b['trigger_diagnostics_5min'],'short':b['tennessee_1min_control'],'dlinear':e,'checks':sentinel},open(Q/'results.json','w'),indent=2)

