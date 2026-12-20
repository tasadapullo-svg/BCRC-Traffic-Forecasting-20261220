from m5 import *
import json,platform,itertools
from PIL import Image
P=R/'paper/SCI_M6'
def read(n):return pd.read_csv(D/(n+'.csv'))
def table(i):return pd.read_csv(P/f'T{i}.csv')
def check(x,y):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)
real=read('real')
rows=[];err=[]
for (net,g,h),df in real.groupby(['net','g','h']):
    z=data(g)
    a=dict(np.load(C/f'{net}{g}h{h}.npz'))
    y=a['y'];v=a['v'];u=a['u'];t=a['t']
    assert (z['split'][t-11]==3).all() and (z['split'][t+60//g]==3).all()
    check(y,z['speed'][t+h//g]);check(v,z['speed'][t])
    valid=np.isfinite(y)
    onset=(v>55)&(y<45)&(v-y>=15)
    for r in df.itertuples():
        l=a[r.method]
        assert np.all((0<=l)&(l<=u)&(u<=85))
        if r.gain==0:assert np.array_equal(l,a['Base'])
        assert r.N==valid.sum() and r.onsets==onset.sum()
        switches=np.vstack([np.zeros(l.shape[1],bool),(l[1:]<45)!=(l[:-1]<45)])
        low=(y<l).sum();high=(y>u).sum();width=(u-l)[valid].mean()
        rate=switches[valid].mean()
        value=(low*10+high)/r.N+width/(2*float(a['w']))+.3*rate
        err.append(abs(value-r.loss))
        check([value,1-(low+high)/r.N,width,low/r.N,high/r.N,((l<=y)&(y<=u))[onset].mean()],[r.loss,r.covered,r.width,r.low,r.high,r.onset_cov])
        rows.append(dict(net=net,g=g,h=h,method=r.method,alerts=(l<45)[valid].mean(),switch=rate,lower=int(low),upper=int(high),onset_hits=int(((l<=y)&(y<=u))[onset].sum())))
pd.DataFrame(rows).to_csv(D/'alerts.csv',index=False)
for label in ['ctm','real','forced']:
    unit=read(label+'_units')
    summ=read(label)
    for (net,g,h),b in unit.groupby(['net','g','h']):
        s=summ.query('net==@net and g==@g and h==@h').set_index('method')
        v=b.pivot(index='unit',columns='method',values='loss')
        n=b[b.method=='Full'].n
        assert len(v)==(60 if label=='ctm' else 14)
        for m,d in b.groupby('method'):
            r=s.loc[m]
            check([d.loss.sum()/d.n.sum(),d.covered.sum()/d.n.sum(),d.hit.sum()/d.onset.sum()],[r.loss,r.covered,r.onset_cov])
        for ref in ['Base','Speed']:
            x=(v.Full-v[ref]).values
            check(x.sum()/n.sum(),s.loc['Full','d'+ref])
            if len(v)==14:
                flips=1-2*((np.arange(2**14)[:,None]>>np.arange(14))&1)
                check(np.mean(abs((flips*x).sum(1))>=abs(sum(x))-1e-10),s.loc['Full','p'+ref])
    idx=summ.query("method=='Full' and net!='DL'")
    p=idx[['pBase','pSpeed']].values.flatten()
    adj=[min(1,max(val*(p>=val).sum() for val in p if val<=test)) for test in p]
    check(adj,idx[['holmBase','holmSpeed']].values.flatten())
ctm=read('ctm')
for r in table(1).itertuples(index=False,name=None):
    z=data(r[0]);mask=np.ones(len(z['speed']),bool) if r[1]=='all' else z['split']==['train','validation','calibration','test'].index(r[1])
    check(r[2:5],[z['speed'][mask].size,z['speed_mask'][mask].sum(),z['full_mask'][mask].sum()])
for r in table(2).itertuples(index=False,name=None):
    x=(ctm if r[0]=='CTM' else real.query("net=='GW' and g==1 and h==5")).set_index('method').loc[r[1]]
    check(r[2:],x[['N','gain','loss','covered','width','low','onsets','onset_cov']].astype(float).values)
for r in table(3).itertuples(index=False,name=None):
    x=(ctm if r[0]=='CTM' else real.query("net=='GW'")).query("method=='Full'").set_index(['g','h']).loc[(r[1],r[2])]
    check(r[3:],x[['gain','dBase','holmBase','dSpeed','holmSpeed','changed']].astype(float).values)
check(table(4).iloc[:,1:].values,read('forced')[['loss','onset_cov','width','low','changed','dBase','loBase','hiBase']].values)
out=read('outages').groupby(['rate','method','seed']).sum(numeric_only=True)
check(table(5).iloc[:,1:5].values,(out.loss/out.n).groupby(level=[0,1]).mean().unstack().values)
assert read('causality')[['q','bounds']].to_numpy().max()==0
assert read('scenarios').residual.max()<1e-9
assert read('windows').event.nunique()==30
assert read('arrival').seed.nunique()==len(read('errors'))==35
for i in range(1,8):
    with Image.open(P/f'Fig{i}.png') as im:assert im.width==4134;im.verify()
    assert (P/f'Fig{i}.pdf').read_bytes().startswith(b'%PDF')
print(len(err),max(err))
(D/'audit.json').write_text(json.dumps(dict(rows=len(err),max_loss_error=max(err),tables=5,figures=7,causal_checks=8,simulation_units=60,arrival_units=35,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',cpu=platform.processor()),indent=2))
