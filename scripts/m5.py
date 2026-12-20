from m5_train import *
import pandas as pd
sys.path.insert(0,str(R/'results_step3_falsification/m3_5_logs'))
from m3_5_obs_aware_core import run_obs_aware_bcrc
def offsets(y,q):
    return np.nanquantile(q[:,0]-y,1-.1/11),np.nanquantile(y-q[:,2],1-1/11),max(1,2*np.nanquantile(abs(y-q[:,1]),.90))
def shadow(y,q,p,s):
    return run_obs_aware_bcrc(y,*q.transpose(1,0,2),np.isfinite(y),None,None,None,*p[:2],s,use_event_ff=False)
def shifts(z,t,g,h,l,modes):
    v=z['speed'][t]
    f=z['volume'][t]*(60/g)
    o=z['occupancy'][t]
    ok=z['full_mask'][t]
    k=f/np.maximum(v*1.609344,5)
    x=z['mileposts']*1.609344
    xp=np.r_[0,np.cumsum(np.random.default_rng(42).permutation(np.diff(x)))]
    lags=np.random.default_rng(42).permutation(np.arange(1,11))
    a={m:np.zeros_like(v,dtype=float) for m in modes if m not in ['Base','Roll','Forced']}
    for rev in [False,True]:
        if rev and 'Reverse' not in a:continue
        for d in range(1,11):
            i,j=np.nonzero((v[:,d:]>45)&(v[:,:-d]<45)&(v[:,d:]-v[:,:-d]>=12) if not rev else (v[:,:-d]>45)&(v[:,d:]<45)&(v[:,:-d]-v[:,d:]>=12))
            up=j if rev else j+d
            dn=j+d if rev else j
            u,b=(i,up),(i,dn)
            dk=k[b]-k[u]
            w=(f[b]-f[u])/np.maximum(dk,2)
            good=ok[u]&ok[b]&(dk>2)&(w<0)
            amp=np.maximum(l[u]-v[b],0)
            for m,r in a.items():
                if rev!=(m=='Reverse'):continue
                dist=xp if m=='Shuffle' else x
                distance=abs(dist[up]-dist[dn])
                if m=='Shuffle' and np.allclose(np.diff(x),np.diff(x)[0]):distance=lags[d-1]*np.diff(x)[0]
                tau=60*distance/(15 if m in ('Fixed','Speed') else np.clip(-w,8,25))
                mask=True if m=='Speed' else good if m=='NoOcc' else good&(o[b]>o[u])
                np.maximum.at(r,u,np.where(mask,amp*np.exp(-.5*((tau-h)/max(3,h*.5))**2),0))
    if 'Roll' in modes:a['Roll']=np.roll(a['Full'],11,axis=1)
    if 'Forced' in modes:a['Forced']=a['Full']
    a['Base']=np.zeros_like(l)
    return a
def loss(y,l,u,w):
    return np.where(np.isfinite(y),10.*(y<l)+(y>u)+.5*(u-l)/w+.3*np.abs(np.diff((l<45).astype(int),axis=0,prepend=(l[:1]<45).astype(int))),0)
def bound(l,r,c):return np.maximum(0,l-np.minimum(c*r,24))
def run(z,t,q,g,h,p,modes,gains=None,truth=None):
    y=z['speed'][t+h//g]
    l,u,r=shadow(y,q,p,h//g)
    l,u=l.clip(0,85),u.clip(0,85)
    if truth is not None:y=truth
    a=shifts(z,t,g,h,l,modes)
    if gains is None:
        gains={m:(1 if m=='Forced' else min([0,.5,1,1.5],key=lambda c:loss(y,bound(l,b,c),u,p[2]).sum())) for m,b in a.items()}
    return dict(y=y,u=u,r=r,t=t,v=z['speed'][t],w=p[2],**{m:bound(l,b,gains[m]) for m,b in a.items()}),gains
def summarize(A,gains,days,tag):
    y,u,v=A['y'],A['u'],A['v']
    ok=np.isfinite(y)
    onset=(v>55)&(y<45)&(v-y>=15)
    for m,c in gains.items():
        l=A[m]
        within=(y>=l)&(y<=u)
        vals=dict(n=ok,loss=loss(y,l,u,A['w']),covered=within,width=(u-l)*ok,low=y<l,high=y>u,onset=onset,hit=within&onset,changed=(l<A['Base'])*ok,shift=(A['Base']-l)*ok)
        mat=np.array([np.bincount(days,weights=b.sum(1)) for b in vals.values()]).T
        for i,row in enumerate(mat):yield dict(**tag,unit=i,method=m,gain=c,**dict(zip(vals,row)))
def stats(rows,label):
    import itertools
    df=pd.DataFrame(rows)
    df.to_csv(D/f'{label}_units.csv',index=False)
    out=[]
    for key,b in df.groupby(['net','g','h']):
        n=b.unit.max()+1
        rng=np.random.default_rng(42)
        signs=np.array(list(itertools.product([-1,1],repeat=n))) if n<=14 else rng.choice([-1,1],(50000,n))
        ix=rng.integers(n,size=(2000,n))
        for m,d in b.groupby('method'):
            s=d.sum(numeric_only=True)
            row=dict(zip(['net','g','h'],key),method=m,gain=d.gain.iloc[0],N=int(s.n),onsets=int(s.onset),onset_cov=s.hit/max(1,s.onset))
            for col in ['loss','covered','width','low','high','changed','shift']:row[col]=s[col]/s.n
            for ref in ['Base','Speed']:
                diff=d.loss.values-b[b.method==ref].loss.values
                boot=diff[ix].sum(1)/d.n.values[ix].sum(1)
                row['d'+ref]=diff.sum()/s.n
                row['lo'+ref],row['hi'+ref]=np.quantile(boot,[.025,.975])
                extreme=(abs(signs@diff)>=abs(diff.sum())-1e-10).sum()
                row['p'+ref]=(extreme+int(n>14))/(len(signs)+int(n>14))
            out.append(row)
    a=pd.DataFrame(out)
    idx=a.index[(a.method=='Full')&(a.net!='DL')]
    p=a.loc[idx,['pBase','pSpeed']].values.ravel()
    order=p.argsort()
    a.loc[idx,['holmBase','holmSpeed']]=np.maximum.accumulate(p[order]*np.arange(len(p),0,-1))[order.argsort()].clip(0,1).reshape(-1,2)
    a.to_csv(D/f'{label}.csv',index=False)
def split(g,name,k):
    f=np.load(C/f'{name}{g}_{k}.npz')
    return f['t'],f['q']
if __name__=='__main__':
    rows=[];params=[]
    for g in [1,5]:
        z=data(g)
        for name in ['GW','DL']:
            tc,qc=split(g,name,2);tt,qt=split(g,name,3)
            for j,h in enumerate(H):
                print(g,name,h,flush=True)
                b=len(tc)//2
                p=offsets(z['speed'][tc[:b-h//g]+h//g],qc[:b-h//g,j])
                modes=['Base','Speed','Full','Forced']+(['Reverse','Fixed','NoOcc','Shuffle','Roll'] if name=='GW' else [])
                ac,gains=run(z,tc[b:],qc[b:,j],g,h,p,modes)
                a,_=run(z,tt,qt[:,j],g,h,p,modes,gains)
                tag=dict(net=name,g=g,h=h)
                params.append(dict(**tag,ql=p[0],qh=p[1],w=p[2],**gains))
                rows.extend(summarize(a,gains,tt*g//1440-tt[0]*g//1440,tag))
                np.savez(C/f'{name}{g}h{h}.npz',**a)
                if (name,g,h)==('GW',1,5):np.savez(C/'cal.npz',**ac)
    pd.DataFrame(params).to_csv(D/'parameters.csv',index=False)
    stats(rows,'real')
