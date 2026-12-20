from m5 import *
def sim(seed):
    rng=np.random.default_rng(seed)
    w=rng.uniform(12,24);cap=14000*w/(100+w)
    demand=cap*rng.uniform(.7,.9);out=cap*rng.uniform(.28,.55)
    k=np.full(50,demand/100)
    residual=0;hist=[]
    for t in range(720):
        d=np.minimum(100*k,cap);s=np.minimum(w*(140-k),cap)
        f=np.r_[min(demand,s[0]),np.minimum(d[:-1],s[1:]),min(d[-1],out if 180<=t<420 else cap)]
        b=k.sum()
        k=k-np.diff(f)/180
        residual=max(residual,abs((k.sum()-b)*.5-(f[0]-f[-1])/360))
        hist.append(k[::-1].copy())
    k=np.array(hist).reshape(120,6,50).mean(1)
    q=np.minimum(100*k,w*(140-k))
    v=q/k/1.609344
    z=dict(speed=v+rng.normal(0,1,v.shape),volume=q*rng.uniform(.97,1.03,v.shape)/60,occupancy=k/1.4,full_mask=np.ones_like(v,bool),mileposts=np.arange(50)*.5/1.609344)
    first=np.where((v<45).any(0),(v<45).argmax(0),-1)
    errors=[]
    for j in np.flatnonzero(first>=0):
        i=first[j]
        for a in range(j+1,min(50,j+11)):
            if first[a]<=i:continue
            speed=z['speed'][i]*1.609344
            flow=z['volume'][i]*60
            den=flow/speed
            if den[j]-den[a]<=2 or flow[j]>=flow[a]:continue
            est=np.clip((flow[a]-flow[j])/(den[j]-den[a]),8,25)
            errors.append([seed,j,a,i,first[a],30*(a-j)/est,2*(a-j)])
    return z,dict(seed=seed,w=w,demand=demand,out=out,residual=residual,cells=(first>=0).sum()),errors,v
if __name__=='__main__':
    modes=['Base','Speed','Full','Reverse','Fixed','Shuffle','Roll','Forced']
    t=np.arange(115)
    runs=[sim(i) for i in range(90)]
    def forecast(z):return np.repeat(z['speed'][t,None],3,axis=1)
    p=offsets(np.vstack([z['speed'][5:] for z,*_ in runs[:15]]),np.vstack([forecast(z) for z,*_ in runs[:15]]))
    # Select gains using raw, uncapped offers.
    totals={m:np.zeros(4) for m in modes}
    for z,*_ in runs[15:30]:
        y=z['speed'][5:]
        l,u,_=shadow(y,forecast(z),p,5)
        for m,b in shifts(z,t,1,5,l.clip(0,85),modes).items():
            for i,c in enumerate([0,.5,1,1.5]):totals[m][i]+=loss(y,bound(l.clip(0,85),b,c),u.clip(0,85),p[2]).sum()
    gains={m:(1 if m=='Forced' else x.argmin()/2) for m,x in totals.items()}
    rows=[]
    for j,(z,meta,errors,v) in enumerate(runs[30:]):
        a,_=run(z,t,forecast(z),1,5,p,modes,gains)
        if not j:np.savez(C/'ctm.npz',true=v,**a)
        for row in summarize(a,gains,np.zeros(len(t),int),dict(net='CTM',g=1,h=5)):
            row['unit']=j;rows.append(row)
    stats(rows,'ctm')
    pd.DataFrame([r[1] for r in runs]).to_csv(D/'scenarios.csv',index=False)
    pd.DataFrame(sum([r[2] for r in runs[30:]],[]),columns=['seed','dn','up','start','arrival','estimated','fixed']).to_csv(D/'arrival.csv',index=False)
