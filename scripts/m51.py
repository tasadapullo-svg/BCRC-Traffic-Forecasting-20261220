"""I-24W M5.1. Run from the repository with Python, numpy, pandas, scipy and matplotlib."""
from pathlib import Path
import gzip,re,hashlib,json,sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data_external/radar_FAST_R3'
OUT=ROOT/'results_m5_1'
OUT.mkdir(exist_ok=True)
M=pd.read_csv(RAW/'manifest.csv',dtype={'date':str}).query("role=='main'").reset_index(drop=True)
assert M.date.tolist()==list(pd.date_range('2023-09-11',periods=49).astype(str))
MP=np.array(M.miles.iloc[0].split('|'),float)
assert len(MP)==50 and M.miles.nunique()==1 and (np.diff(MP)>0).all()
SPLITS=['train','validation','calibration','test']
def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.8g')
def topology():
    # Only static lane identity and road geometry. Never use November measurements.
    links={}
    p=next((ROOT/'data_external/radar').rglob('R3_TSS-11132023--1.dat.gz'))
    with gzip.open(p,'rt') as f:
        next(f)
        for line in f:
            if not line.startswith('00:0'):break
            parts=line.split(', ')
            m=re.match(r'R3G-00I24-([0-9.]+)W ',parts[4])
            if m and float(m[1]) in MP:
                k=parts[5].split(':')[0]
                rec=(float(m[1]),parts[4],not re.search('Ramp|Auxiliary',parts[4]))
                assert links.setdefault(k,rec)==rec
    assert len({x[0] for x in links.values() if x[2]})==50
    return links
def aggregate(a,step):
    s=a.reshape(-1,step,len(MP),a.shape[-1]).sum(1)
    n,vn,sv,qv,svq,qn,q,on,o=s.transpose(2,0,1)
    v=np.divide(sv,vn,out=np.full_like(sv,np.nan),where=vn>0)
    np.divide(svq,qv,out=v,where=qv>0)
    occ=np.divide(o,on,out=np.full_like(o,np.nan),where=on>0)
    vol=np.where(qn>0,q,np.nan)
    complete=(n==2*step)&(vn==n)&(qn==n)&(on==n)&(q>0)
    return dict(speed=v.astype('f'),volume=vol.astype('f'),occupancy=occ.astype('f'),
                reports=n.astype('uint16'),speed_mask=np.isfinite(v),full_mask=complete)
def day(idx):
    d=M.iloc[idx]
    file=RAW/(d.date+'.csv')
    assert hashlib.sha256(file.read_bytes()).hexdigest()==d.sha256
    df=pd.read_csv(file,usecols=['link_update_time','speed','volume','occupancy','milemarker','lane_dict_text'])
    assert len(df)==d.rows
    links=topology()
    sig=df.lane_dict_text.str.findall(r"'(\d+)':").map(tuple)
    roles={}
    for ids in sig.unique():
        vals={links.get(k) for k in ids if k!='3778'}
        if '3778' in ids:assert set(ids)=={'3775','3776','3777','3778'}
        if None in vals or len(vals)!=1:raise ValueError((idx,ids,vals))
        mile,_,main=vals.pop()
        roles[ids]=(mile,main)
    assert np.array_equal(df.milemarker,[roles[z][0] for z in sig])
    keep=df.lane_dict_text.str.contains('Lane1',regex=False).to_numpy()
    assert np.array_equal(keep,[roles[z][1] for z in sig])
    # November labels are an independent topology check, not measurement features.
    lane4=df.lane_dict_text.str.contains("'3778':",regex=False)
    blank3778=df.lane_dict_text[lane4].str.contains("Lane4']",regex=False).sum()
    df=df[keep].copy()
    ts=pd.to_datetime(df.link_update_time,format='ISO8601')
    assert str(ts.dt.tz).endswith('-05:00') and ts.min().date()==ts.max().date()==pd.Timestamp(d.date).date()
    n0=len(df)
    df=df.drop_duplicates()
    exact=n0-len(df)
    df=df.drop_duplicates(['link_update_time','milemarker','speed','volume','occupancy'])
    equivalent=n0-len(df)-exact
    clash=df.duplicated(['link_update_time','milemarker'],keep=False)
    df=df[~clash]
    ts=ts.loc[df.index]
    minute=(ts.dt.hour*60+ts.dt.minute).to_numpy()
    key=minute*len(MP)+np.searchsorted(MP,df.milemarker)
    v,q,o=[df[k].to_numpy() for k in ['speed','volume','occupancy']]
    vm=(v>=0)&(v<=120)
    qm=np.isfinite(q)&(q>=0)
    om=(o>=0)&(o<=100)
    w=np.where(vm&qm,q,0.)
    vs=np.where(vm,v,0.)
    arrays=[np.bincount(key,weights=x,minlength=1440*len(MP)) for x in
            (None,vm,vs,w,w*vs,qm,np.where(qm,q,0.),om,np.where(om,o,0.))]
    a=np.stack(arrays,-1).reshape(1440,len(MP),-1)
    stats=dict(date=d.date,raw=len(keep),excluded_nonmain=len(keep)-n0,duplicates=exact,equivalent=equivalent,placeholder3778=blank3778,rows3778=lane4.sum(),conflicting_rows=int(clash.sum()),main=len(df),
               invalid_speed=int((~vm&np.isfinite(v)).sum()),missing_speed=int(np.isnan(v).sum()),
               invalid_q=int((~qm&np.isfinite(q)).sum()),invalid_o=int((~om&np.isfinite(o)).sum()),
               absent_min=int((a[:,:,0].sum(1)==0).sum()),median_gap_s=ts.groupby(df.milemarker).diff().abs().dt.total_seconds().median())
    grids={}
    for step in [1,5]:
        g=aggregate(a,step)
        if step==5:
            for k in ['speed_mask','full_mask']:
                g[k]&=grids[1][k].reshape(-1,5,len(MP)).all(1)
            for k in ['speed','volume','occupancy']:
                g[k][~np.isfinite(grids[1][k]).reshape(-1,5,len(MP)).all(1)]=np.nan
        grids[step]=g
    # Confirm truncated raw input reproduces all closed windows before noon.
    if idx in (0,21,28,35,48):
        take=minute<720
        partial=np.stack([np.bincount(key[take],weights=None if x is None else x[take],minlength=720*len(MP))
                          for x in (None,vm,vs,w,w*vs,qm,np.where(qm,q,0.),om,np.where(om,o,0.))],-1)
        assert np.array_equal(partial,a[:720].reshape(-1,9))
    return grids,stats
def build():
    links=topology()
    save('lane_map',[dict(lane_id=k,mp=v[0],link=v[1],mainline=v[2]) for k,v in sorted(links.items())])
    with ProcessPoolExecutor(4) as pool:result=list(pool.map(day,range(49)))
    save('daily',[s for g,s in result])
    for step in [1,5]:
        z={k:np.concatenate([g[step][k] for g,s in result]) for k in result[0][0][step]}
        t=np.arange(step,49*1440+1,step)
        z.update(end_local=np.datetime64('2023-09-11T00:00')+t.astype('timedelta64[m]'),mileposts=MP,
                 split=np.searchsorted([21,28,35],(t-1)//1440,side='right').astype('u1'))
        assert not (z['full_mask']&~z['speed_mask']).any()
        np.savez_compressed(OUT/f'i24w_{step}min.npz',**z)
        print(step,z['speed_mask'].mean(),z['full_mask'].mean(),flush=True)


def runs(x):
    return np.flatnonzero(np.diff(np.r_[False,x,False].astype(int))).reshape(-1,2)
def longest(x):
    return max((int(b-a) for a,b in runs(x)),default=0)
def stamp(t):
    return np.datetime_as_string(t,unit='m')
def quality():
    rows=[]
    for step in [1,5]:
        z=dict(np.load(OUT/f'i24w_{step}min.npz'))
        for k,label in enumerate(SPLITS+['all']):
            sel=z['split']==k if k<4 else z['split']>=0
            for j,mile in enumerate(MP):
                v=z['speed'][sel,j]
                valid=np.isfinite(v)
                f=z['full_mask'][sel,j]
                rows.append(dict(grid_min=step,split=label,mp=mile,total=len(v),speed_n=valid.sum(),full_n=f.sum(),
                    speed_rate=valid.mean(),full_rate=f.mean(),longest_gap_min=step*longest(~valid),
                    speed_p05=np.nanpercentile(v,5),median_mph=np.nanmedian(v),speed_p95=np.nanpercentile(v,95),
                    low_share=(v<45).sum()/valid.sum(),above85=(v>85).sum(),median_count=np.nanmedian(z['volume'][sel,j][f]),
                    median_occ=np.nanmedian(z['occupancy'][sel,j][f]),report_count_mismatch=(z['reports'][sel,j]!=2*step).sum()))
    save('station_quality',rows)

def crossings(v,thr):
    # Timestamp is the first low minute. The next two samples confirm it retrospectively.
    a=pd.DataFrame(v)
    past=a.shift(1).rolling(10,min_periods=10).max().to_numpy()
    return ((past>55)&(a.shift(1).to_numpy()>=thr)&(v<thr)&
            (a.shift(-1).to_numpy()<thr)&(a.shift(-2).to_numpy()<thr))
def fit(candidates):
    # Select by station count and onset time only. No constraint on speed or direction.
    chains=[]
    for j,t in candidates:
        if not chains or j!=chains[-1][-1][0]+1 or abs(t-chains[-1][-1][1])>12:
            chains.append([])
        chains[-1].append((j,t))
    chain=max(chains,key=lambda c:(len(c),-min(t for j,t in c)),default=[])
    fields=dict(n_chain=len(chain),span_km=0.,span_min=0,signed_kmh=np.nan,rho=np.nan,residual_min=np.nan,status='few_stations')
    if len(chain)<4:return fields,chain
    from scipy.stats import theilslopes,spearmanr
    j,t=np.array(chain).T
    x=MP[j]*1.609344
    fields.update(span_km=np.ptp(x),span_min=np.ptp(t))
    if np.ptp(x)<1 or np.ptp(t)<3:
        fields['status']='short_span'
        return fields,chain
    # On westbound I-24 larger mileposts are upstream. Signed speeds follow traffic.
    slope=theilslopes(t,x).slope
    rho=spearmanr(x,t).statistic
    resid=np.median(abs((t-slope*x)-np.median(t-slope*x)))
    fields.update(rho=rho,residual_min=resid)
    if abs(rho)<.8 or resid>3 or slope==0:
        fields['status']='weak_fit'
    else:
        fields.update(status='upstream' if slope>0 else 'downstream',signed_kmh=-60/slope)
    return fields,chain
def catalogue(z,threshold=40,gap=60):
    v=z['speed']
    end=z['end_local']
    ok=np.isfinite(v).sum(1)>=40
    low=v<45
    pair=low[:,1:]&low[:,:-1]
    tr=crossings(v,threshold)
    events=[];points=[]
    for k,label in enumerate(SPLITS):
        for left,right in runs(ok&(z['split']==k)):
            if right-left<3:continue
            a=pair[left:right]
            active=np.flatnonzero((a[:-2]&a[1:-1]&a[2:]).any(1))+left
            if not len(active):continue
            for group in np.split(active,np.where(np.diff(active)>=gap+3)[0]+1):
                start=int(group[0]); stop=int(group[-1])+3
                event=len(events)+1
                # Require enough observed quiet time on both sides.
                censored=start-left<gap or right-stop<gap
                b=max(left+10,start-15)
                e=min(stop,start+60,right-2)
                cand=[]
                if e>b:
                    for j in np.flatnonzero(tr[b:e].any(0)):
                        t=int(b+tr[b:e,j].argmax())
                        cand.append((j,t))
                fields,chain=fit(cand)
                events.append(dict(event_id=event,split=label,onset=stamp(end[start]),last_low=stamp(end[stop-1]),
                    span_minutes=stop-start,active_triplets=len(group),max_low_sites=int(low[start:stop].sum(1).max()),
                    censored=censored,n_crossings=len(cand),**fields))
                for j,t in cand:
                    points.append(dict(event_id=event,mp=MP[j],first_low=stamp(end[t]),confirm=stamp(end[t+2]),
                        relative_min=t-start,speed_mph=v[t,j],in_chain=(j,t) in chain))
    return pd.DataFrame(events),points
def describe(x):
    w=-x.loc[x.status=='upstream','signed_kmh']
    return dict(events=len(x),upstream=len(w),downstream=(x.status=='downstream').sum(),
                unresolved=(~x.status.isin(['upstream','downstream'])).sum(),
                below8=(w<8).sum(),within8_25=w.between(8,25).sum(),above25=(w>25).sum(),
                **{f'p{i}_kmh':w.quantile(i/100) for i in [5,25,50,75,95]})
def analyze():
    quality()
    z=dict(np.load(OUT/'i24w_1min.npz'))
    gaps=[]
    for name,flag in [('no_reports',z['reports'].sum(1)==0),('under_40_valid',np.isfinite(z['speed']).sum(1)<40)]:
        for i,j in runs(flag):
            gaps.append(dict(reason=name,first_end=stamp(z['end_local'][i]),last_end=stamp(z['end_local'][j-1]),minutes=j-i))
    save('gaps',gaps)
    results=[]
    for th,g in [(40,60),(35,60),(45,60),(40,45),(40,90)]:
        a,p=catalogue(z,th,g)
        u=a[~a.censored]
        if (th,g)==(40,60):
            save('episodes_all',a);save('events',u);save('crossings',p)
            print(a.status.value_counts(),len(a),len(u))
            print(u[['onset','n_chain','signed_kmh']].dropna().head(10))
        for label in ['all']+SPLITS:
            x=u if label=='all' else u[u.split==label]
            results.append(dict(threshold_mph=th,separation_min=g,split=label,**describe(x)))
    save('sensitivity',results)
    print(pd.DataFrame(results).query("split=='all'").to_string(index=False))

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a=pd.read_csv(OUT/'events.csv')
    d=pd.read_csv(OUT/'daily.csv')
    h=pd.read_csv(OUT/'station_quality.csv').query("split=='all'")
    g=pd.read_csv(OUT/'gaps.csv')
    p=pd.read_csv(OUT/'crossings.csv')
    s=pd.read_csv(OUT/'sensitivity.csv')
    all_e=pd.read_csv(OUT/'episodes_all.csv')
    assert (d.raw==d[['excluded_nonmain','duplicates','equivalent','conflicting_rows','main']].sum(axis=1)).all()
    assert (pd.to_datetime(a.onset).iloc[1:].values-pd.to_datetime(a.last_low).iloc[:-1].values>=np.timedelta64(61,'m')).all()
    for step in (1,5):
        z=dict(np.load(OUT/f'i24w_{step}min.npz'))
        assert np.isfinite(z['speed']).shape==(70560//step,50)
        assert np.array_equal(z['speed_mask'],np.isfinite(z['speed']))
        assert (np.diff(z['end_local'])==np.timedelta64(step,'m')).all()
        for k in ['speed','volume','occupancy']:assert np.isfinite(z[k][z['full_mask']]).all()
        if step==1:one=z
        else:
            for k in ['full_mask','speed_mask']:assert np.array_equal(z[k],one[k].reshape(-1,5,50).all(1))
    assert one['reports'].sum()==d.main.sum()
    assert (np.diff(a.event_id)>0).all()
    # A sign reversal must reverse the fitted speed; a simultaneous drop is unresolved.
    assert fit([(j,j*3) for j in range(6)])[0]['signed_kmh']<0
    assert fit([(j,20-j*3) for j in range(6)])[0]['signed_kmh']>0
    assert not np.isfinite(fit([(j,1) for j in range(6)])[0]['signed_kmh'])
    w=a.query("status=='upstream'").copy()
    w['magnitude']=-w.signed_kmh
    w['day']=w.onset.str[:10]
    rng=np.random.default_rng(42)
    groups=[w.loc[w.day==day,'magnitude'].values for day in M.date]
    boot=[np.median(np.concatenate([groups[i] for i in idx])) for idx in rng.integers(0,49,(5000,49))]
    lo,hi=np.quantile(boot,[.025,.975])
    strong=a.query('n_chain>=6 and span_min>=5')
    save('wave_summary',[dict(selection='primary',**describe(a)),dict(selection='at_least_6_sites_5_min',**describe(strong))])
    summary=dict(days=len(d),raw=int(d.raw.sum()),main=int(d.main.sum()),candidate=len(all_e),censored=int(all_e.censored.sum()),
        event_days=a.onset.str[:10].nunique(),wave_days=w.day.nunique(),median_day_bootstrap_95=[lo,hi],
        min_kmh=w.magnitude.min(),max_kmh=w.magnitude.max(),**describe(a))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,default=lambda v:v.item(),allow_nan=False)+'\n')
    print(summary,describe(strong))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,2,figsize=(12,7.8),layout='constrained')
    teal='#006b71';blue='#22425e';rust='#b34a24'
    ax=axs[0,0]
    for step,color in [(1,teal),(5,rust)]:
        sub=h[h.grid_min==step]
        ax.plot(sub.mp,100*sub.full_rate,'o-',ms=3,lw=1.2,color=color,label=f'{step} min')
    ax.set(xlabel='Westbound milepost',ylabel='Complete windows (%)',ylim=(80,100))
    ax.legend(frameon=False,ncols=2,loc='lower right')
    ax=axs[0,1]
    x=np.arange(4)
    for column,color,name in [('events','#c9d9de','Eligible episodes'),('upstream',teal,'Upstream fronts')]:
        y=s[column].iloc[1:5].values
        bars=ax.bar(x+(-.18 if column=='events' else .18),y,.36,color=color,label=name)
        ax.bar_label(bars,padding=2)
    ax.set_xticks(x,['Training','Validation','Calibration','Test'])
    ax.set(ylabel='Count',ylim=(0,46))
    ax.legend(frameon=False,ncols=2,loc='upper center',fontsize=9)
    ax=axs[1,0]
    ax.axvspan(8,25,color='#e3f0ed',label='Historical model range')
    sorted_w=np.sort(w.magnitude)
    ax.step(np.r_[0,sorted_w,40],np.r_[0,np.arange(1,len(w)+1)*100/len(w),100],where='post',color=teal,lw=2)
    ax.axvline(w.magnitude.median(),ls='--',color=blue,label=f'Median {w.magnitude.median():.2f}')
    ax.set(xlabel='Upstream speed magnitude (km/h)',ylabel='Cumulative share (%)',ylim=(0,105),xlim=(0,40))
    ax.legend(frameon=False,fontsize=9,loc='lower right')
    ax=axs[1,1]
    from scipy.stats import theilslopes
    ex=w[w.n_chain>=6].copy()
    row=ex.loc[(ex.magnitude-w.magnitude.median()).abs().idxmin()]
    pts=p[(p.event_id==row.event_id)&p.in_chain]
    xx=pts.mp.values*1.609344;yy=pts.relative_min.values
    m=theilslopes(yy,xx).slope
    ax.scatter(pts.mp,yy,c=teal,s=36,zorder=2)
    ax.plot(pts.mp,m*xx+np.median(yy-m*xx),color=rust,lw=1.5,label=f'{row.magnitude:.2f} km/h upstream')
    ax.legend(frameon=False)
    ax.set(xlabel='Westbound milepost (increases upstream)',ylabel='First crossing relative to onset (min)')
    for ax,title in zip(axs.flat,['A   Availability of speed, flow and occupancy','B   Episode selection by time split',f'C   Propagation speeds of {len(w)} fitted fronts',f'D   Episode {row.event_id}  |  {row.onset[:10]}']):
        ax.set_title(title,loc='left',fontweight='bold',color=blue,pad=10,fontsize=12)
        ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    for ext,dpi in [('png',150),('pdf',300)]:fig.savefig(OUT/('wave_audit.'+ext),dpi=dpi)
    plt.close(fig)
if __name__=='__main__':
    if '--build' in sys.argv:build()
    if '--analyze' in sys.argv:
        analyze()
        report()
