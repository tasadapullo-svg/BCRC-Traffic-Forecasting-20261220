from base import *
import itertools
rows=[];tests=[];problems=[]
def check(r,metric,data,mask,block,tag):
 idx=np.arange(0,len(data),block);den=np.add.reduceat(mask.sum(1),idx)
 num=np.add.reduceat(np.where(mask,data,0).sum(1,dtype=float),idx)
 yes=den>0;num=num[yes];den=den[yes]
 j=np.random.default_rng(42).integers(len(num),size=(2000,len(num)))
 ci=np.percentile(num[j].sum(1)/den[j].sum(1),[2.5,97.5])
 val=num.sum()/den.sum();ref=r[metric]
 err=max(abs(val-ref['val']),*abs(ci-ref['ci95']))
 if err>.00011 or den.sum()!=ref['n']:problems.append((tag,metric,err))
 rows.append([*tag,metric,den.sum(),val,*ci,ref['val'],*ref['ci95'],err])
 return num/den
def flip(diff):
 signs=np.array(list(itertools.product([-1,1],repeat=len(diff))))
 return (abs(signs@diff)>=abs(sum(diff))-1e-10).mean()
for h in (5,10,15):
 counts={}
 for key,r in b['tennessee_1min_control'][f'h{h}_{h}min'].items():
  z=np.load(f'short_{h}_{key}.npz');y,m,v,l,u=[z[k] for k in 'ymclu'];mask=(m>0)&(v>55)&(y<45)&(v-y>=15);hit=(y>=l)&(y<=u)
  check(r,sh,hit,mask,360,['I24W_1min','Persistence',h,key])
  counts[key]=np.add.reduceat((hit&mask).sum(1),np.arange(0,len(y),360))
 for key in counts:
  if key==obs:continue
  diff=counts[obs]-counts[key]
  tests.append(['I24W_1min',h,key,flip(diff),min(1,9*flip(diff)),None,len(diff)])
print('short',tests)
for ds in [la,w,bay,ea]:
 if ds not in a['datasets']:continue
 for model in (['raw','dl'] if ds in [la,w] else ['raw']):
  for h in ([3,6,12] if model=='raw' else [12]):
   if ds in (ea,w) and h!=12:continue
   table=md(ds,h) if model=='raw' else e['second_backbone_dlinear'][ds]['horizons']['h12_60min']
   vectors={}
   for key,r in table.items():
    if loss not in r:continue
    z=np.load(f'{model}_{ds}_{h}_{key}.npz');y,m,p,v,l,u=[z[k] for k in 'ympclu'];mask=m>.5;hit=(y>=l)&(y<=u)
    block=r['block_steps'];tag=[ds,model,h,key];width=np.maximum(u-l,0)
    lss=(y<l)*10.+(y>u)+.5*(width/max(float(z['w']),1))+.3*np.abs(np.diff((l<45).astype(int),axis=0,prepend=(l[:1]<45).astype(int)))
    vectors[key]=check(r,loss,lss,mask,block,tag)
    if h==12:
     check(r,wi,width,mask,block,tag)
     for metric,sub in [(sh,(v>55)&(y<45)&(v-y>=15)),('free_flow_cov',y>55),('expost_transition_cov',(y>=25)&(y<=55)),('exante_highrisk_cov',p<=55)]:
      check(r,metric,hit,mask&sub,block,tag)
   if model=='raw' and h==12:
    stats=rec(ds)['stats_ObsAware_vs_baselines_L_eng_net'];ps={}
    for k in stats:
     x,y=vectors[obs],vectors[k];diff=x-y
     perm=np.random.default_rng(42).choice([-1.,1.],size=(2000,len(x)))
     ps[k]=((abs((perm*diff).mean(1))>=abs(diff.mean())-1e-12).sum()+1)/2001
    adj=0
    for j,k in enumerate(sorted(ps,key=ps.get)):
     adj=min(1,max(adj,ps[k]*(len(ps)-j)))
     delta=np.sign(vectors[obs][:,None]-vectors[k]).mean()
     if abs(stats[k]['p_holm']-adj)>.00011 or abs(stats[k]['cliffs_delta']-delta)>.00011:problems.append((ds,k,'tests',adj,delta,stats[k]))
     tests.append([ds,60,k,ps[k],adj,delta,len(x)])
   print(ds,model,h,len(rows),len(problems),problems[:2])
pd.DataFrame(rows,columns='dataset backbone h_steps method metric n estimate lower upper source source_lo source_hi max_abs_error'.split()).to_csv(Q/'metrics.csv',index=False)
pd.DataFrame(tests,columns='dataset minutes comparator p adjusted_p cliffs_delta blocks'.split()).to_csv(Q/'tests.csv',index=False)
Path('problems.txt').write_text(str(problems))
assert not problems
