from m5 import *
import time,tracemalloc
def review(a,cost,rho,theta=None):
    y,u,l,r=a['y'],a['u'],a['Full'],a['r']
    valid=np.isfinite(y)
    priority=np.argsort(-r,axis=1,kind='stable')[:,:2]
    take=np.zeros_like(valid)
    np.put_along_axis(take,priority,True,axis=1)
    def delta(th):
        m=take&(r>=th)&valid
        money=.3*m.sum()
        saved=cost*rho*(m&(y<l)).sum()
        return (money-saved)/valid.sum(),saved/max(money,1e-9),m.sum()/valid.sum()
    if theta is None:
        return min([np.inf]+[t for t in np.arange(0,1.21,.1) if delta(t)[1]>=1.25],key=lambda t:delta(t)[0])
    d,roi,rate=delta(theta)
    return dict(cost=cost,accuracy=rho,threshold=theta,rate=rate,roi=roi,vs_none=d,vs_fixed=d-delta(0)[0])
def extras():
    a=dict(np.load(C/'GW1h5.npz'));cal=dict(np.load(C/'cal.npz'))
    pd.DataFrame([review(a,c,r,review(cal,c,r)) for c in (5,10,20) for r in (.75,.85,.95)]).to_csv(D/'review.csv',index=False)
    z=data(1);t=a['t'];q=split(1,'GW',3)[1][:,0]
    p=pd.read_csv(D/'parameters.csv').iloc[0]
    tc,qc=split(1,'GW',2)
    end=len(tc)//2-5
    par=offsets(z['speed'][tc[:end]+5],qc[:end,0])
    modes=['Base','Speed','Full','Fixed','NoOcc','Reverse','Roll','Shuffle']
    gains={m:float(m!='Base') for m in modes}
    b,_=run(z,t,q,1,5,par,modes,gains)
    stats(list(summarize(b,gains,t//1440-t[0]//1440,dict(net='GW',g=1,h=5))),'forced')
    events=pd.read_csv(R/'results_m5_1/events.csv').query("split=='test'")
    rows=[]
    losses={m:loss(a['y'],a[m],a['u'],a['w']) for m in ['Full','Base','Speed','Forced']}
    for e in events.itertuples():
        start=np.datetime64(e.onset)
        mask=(z['end_local'][t+5]>=start)&(z['end_local'][t+5]<start+np.timedelta64(15,'m'))
        for row in summarize({k:v[mask] if np.ndim(v)>0 else v for k,v in a.items()},dict(Full=p.Full,Base=0,Speed=p.Speed,Forced=1),np.zeros(mask.sum(),int),dict(event=e.event_id,status=e.status)):
            row['loss']=losses[row['method']][mask].sum()
            rows.append(row)
    pd.DataFrame(rows).to_csv(D/'windows.csv',index=False)
    rows=[]
    for i in range(6):
        tracemalloc.start()
        start=time.perf_counter()
        run(z,t[:1440],q[:1440],1,5,par,['Full'],dict(Base=0,Full=1))
        ms=(time.perf_counter()-start)*1000/1440
        rows.append(dict(trial=i,ms=ms,peak_MiB=tracemalloc.get_traced_memory()[1]/2**20))
        tracemalloc.stop()
    pd.DataFrame(rows).to_csv(D/'cpu.csv',index=False)
    results=[]
    for g in [1,5]:
        zz=data(g)
        for name in ['GW','DL']:
            tt,qq=split(g,name,3)
            net=model(g,name,zz);net.load_state_dict(torch.load(D/f'{name}{g}.pt',map_location=dev,weights_only=True))
            for cut in (60,150):
                k=tt[cut]
                alt={m:v.copy() for m,v in zz.items()}
                for m in ('speed','occupancy','volume'):alt[m][k+1:]=0 if cut==60 else np.nan
                predq=pred(net,inputs(alt,g),tt[:256])
                x=qq[:256,0]
                def test(v,qq):
                    return run(v,tt[:256],qq, g,5,par,['Full','Speed'],dict(Full=1,Speed=1,Base=0))[0]
                base=test(zz,x);mod=test(alt,predq[:,0])
                err=max(np.max(abs(base[m][:cut+1]-mod[m][:cut+1])) for m in ['Full','Speed','u','Base'])
                results.append(dict(net=name,g=g,cut=cut,q=np.max(abs(qq[:cut+1]-predq[:cut+1])),bounds=err))
    pd.DataFrame(results).to_csv(D/'causality.csv',index=False)
    net=model(1,'GW',z);net.load_state_dict(torch.load(D/'GW1.pt',map_location=dev,weights_only=True))
    rows=[]
    for seed in [42,123,2026]:
        for rate in [0,10,20,40,100]:
            print(seed,rate,flush=True)
            ids=np.random.default_rng(seed).permutation(50)[:rate//2]
            alt={m:v.copy() for m,v in z.items()}
            alt['speed'][:,ids]=np.nan
            alt['full_mask'][:,ids]=False
            qq=pred(net,inputs(alt,1),t)[:,0] if rate else q
            d,gs=run(alt,t,qq,1,5,par,['Full','Forced','Speed'],dict(Base=0,Full=p.Full,Speed=p.Speed,Forced=1),a['y'])
            rows.extend(summarize(d,gs,t//1440-t[0]//1440,dict(seed=seed,rate=rate)))
    pd.DataFrame(rows).to_csv(D/'outages.csv',index=False)
if __name__=='__main__':extras()
