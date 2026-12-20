import sys,inspect,json
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'scripts'))
from m4_run_all_experiments import *
import m4_run_all_experiments as m
out={}
def dump():
    (root/'i24_audit.json').write_text(json.dumps(out,indent=2,allow_nan=False))
def setup(name):
    pkg=load_full_dataset(name)
    s,b=pkg['speed'],pkg['mask']
    T=len(s)
    a,v,c=[int(T*x) for x in (.6,.7,.8)]
    tr=s[:a][b[:a]>.5]
    args=(s,b,a,a+12,v,v+12,c,c+12,T,float(tr.mean()),float(tr.std()+1e-6))
    return pkg,args
def signals(p,h,tier):
    return compute_event_lwr_m4(*(p[k] for k in ['speed','volume','occupancy','mask','mps','is_east']),h,step_min=5,tier=tier,mode='full_lwr')
def trace(d):
    k=d['k']
    r={'tag':out['tag'],'k':k,'mode':d['pert_mode']}
    for name in ['Q','se','dd','dm','lo','hi','rs']:
        a,b=d[name+'_b'][:k+1],d[name+'_p']
        dif=abs(a-b)
        r[name]=[float(dif.max()),float(dif[-1].max()),int((dif!=0).sum())]
    r['x_equal']=all(d['ds_base'][i][0].tobytes()==d['ds_p'][i][0].tobytes() for i in range(k+1))
    out['checks'].append(r)
    r['strides']=[d[x][0][0].strides for x in ('ds_base','ds_p')]
def sentinel():
    p,args=setup('Tennessee_I24_W')
    set_seed(42)
    model,val,ca,te=train_and_infer_dlinear(*args,epochs=12,batch_size=32)
    q,y,b,_,t=ca
    sup=p['supports']
    tuned=equal_budget_tune_m4(y[:,-1],*q[:,-1].transpose(1,0,2),b[:,-1],*[x[t] for x in signals(p,12,'Moderate')],norm_adj(.5*(sup[0]+sup[1])),12,True)
    out.update(val=float(val),checks=[])
    out['patched']=run_sentinel_for_model('W_DL',p,model,*args[-2:],*args[-4:-2],tuned)
    src=inspect.getsource(run_sentinel_for_model).replace('np.ascontiguousarray(x)[None, ...]','x[None, ...]').replace('            max_diff = max','            trace(locals())\n            max_diff = max')
    for tag,code in [('original',src),('copy_only',src.replace('sp_p, mk_p, t_te_start','pkg["speed"].copy(), pkg["mask"].copy(), t_te_start').replace('sp_p, vp, op, mk_p','pkg["speed"].copy(),pkg["volume"].copy(),pkg["occupancy"].copy(),pkg["mask"].copy()')),('keep_layout',src.replace('.copy()',".copy(order='K')")),('contiguous',src.replace('x[None, ...]','np.ascontiguousarray(x)[None, ...]')),('control',src.replace('sp_p, mk_p, t_te_start','pkg["speed"], pkg["mask"], t_te_start').replace('sp_p, vp, op, mk_p','pkg["speed"], pkg["volume"], pkg["occupancy"], pkg["mask"]'))]:
        out['tag']=tag
        env=dict(vars(m),trace=trace)
        exec(code,env)
        out[tag]=env['run_sentinel_for_model'](tag,p,model,*args[-2:],*args[-4:-2],tuned)
        dump()
if __name__=='__main__': sentinel()


def compare(key,y,b,c,q,events,cal,h,w):
    mask=b>.5
    shock=mask&(c>55)&(y<45)&(c-y>=15)
    trig=mask&(events[0]>0)
    def run(on):
        return run_obs_aware_bcrc(y,*q,b,*events,*cal[:2],h,eta_ratio=cal[2],c_sat=cal[3],gamma_event=cal[4],gamma_drop=cal[5],use_event_ff=on)[:2]
    l,u=run(False)
    L,U=run(True)
    def scores(a,z):
        churn=np.diff(a<45,axis=0,prepend=(a[:1]<45))
        return np.array([10.*(y<a),1.*(y>z),.5*np.maximum(z-a,0)/w,.3*churn])[:,mask].mean(1)
    base,full=scores(l,u),scores(L,U)
    miss=mask&(y<l)
    count=lambda x:int(x.sum())
    out[key]=dict(n=count(mask),trig=count(trig),shock=count(shock),hit=count(shock&trig),miss=count(miss),target=count(miss&trig),saved=count(miss&(y>=L)),added=count(mask&(y>=l)&(y<L)),saved_onset=count(shock&miss&(y>=L)),added_onset=count(shock&(y>=l)&(y<L)),loss_off=float(base.sum()),loss_on=float(full.sum()),delta=(full-base).tolist(),gamma=cal[4:],missing_current=count(trig&~np.isfinite(c)))
    if key.startswith("1min"):
        def losses(a,z):
            churn=np.diff(a<45,axis=0,prepend=(a[:1]<45))
            return ((10.*(y<a)+(y>z)+.5*np.maximum(z-a,0)/w+.3*churn)*mask).sum(1)
        starts=np.arange(0,len(y),360)
        sums=np.add.reduceat(losses(L,U)-losses(l,u),starts)
        ns=np.add.reduceat(mask.sum(1),starts)
        ix=np.random.default_rng(42).integers(0,len(ns),(10000,len(ns)))
        out[key].update(block_n=ns.tolist(),block_delta=(sums/ns).tolist(),paired_ci=np.quantile(sums[ix].sum(1)/ns[ix].sum(1),[.025,.975]).tolist())
        if "no_align" in key:
            other=out[key.replace("no_align_","")]
            diff=np.array(other["block_delta"])*ns-sums
            other["full_minus_no_align_ci"]=np.quantile(diff[ix].sum(1)/ns[ix].sum(1),[.025,.975]).tolist()
    print(key,out[key]['loss_on'],flush=True)
    dump()
def gw(name):
    p,args=setup(name)
    set_seed(42)
    _,val,ca,te=train_and_infer_lazy(*args[:2],p['supports'],*args[2:],reweight_trans=1.,epochs=20,batch_size=32)
    sup=p['supports']
    for i,h in enumerate(HORIZONS):
        e=signals(p,h,'Strict')
        q,y,b,c,t=ca
        d=equal_budget_tune_m4(y[:,i],*q[:,i].transpose(1,0,2),b[:,i],*[a[t] for a in e],norm_adj(.5*(sup[0]+sup[1])),h,True)
        q,y,b,c,t=te
        ref=np.load(root/f'results_step4_final_package/review7/raw_{name}_{h}_Obs_Aware_BCRC.npz')
        out[name+str(h)+'_p_diff']=float(abs(ref['p']-q[:,i,1]).max())
        compare(name+str(h),y[:,i],b[:,i],c,q[:,i].transpose(1,0,2),[a[t] for a in e],(d['q_lo_cqr'],d['q_hi_cqr'],*d['acqr_pid_cfg'],*d['obs_ev_cfg']),h,d['w_ref'])
def short():
    d=np.load(root/'results_step3_falsification/data_m1/tennessee_r3_I24_W_1min.npz')
    s=d['speed'].astype('f')
    b=((d['health_mask']>0)&np.isfinite(s)).astype('f')
    n=len(s)
    a,c=int(n*.7)+15,int(n*.8)
    t=np.arange(c+15,n-15)
    for h in [5,10,15]:
        e=compute_event_lwr_m4(s,d['volume'].astype('f'),d['occupancy'].astype('f'),b,d['mileposts'].astype(float),False,h,step_min=1,tier='Moderate',mode='full_lwr')
        r=(np.nan_to_num(s[a:c],nan=60.)-np.nan_to_num(s[a+h:c+h]))[b[a+h:c+h]>.5]
        cal=(float(np.quantile(r,1-ALPHA/11)),float(np.quantile(-r,1-ALPHA*10/11)),.03,.25,10.,.4)
        compare('1min_W'+str(h),np.nan_to_num(s[t+h]),b[t+h],s[t],[np.nan_to_num(s[t],nan=60.)]*3,[x[t] for x in e],cal,h,max(1.,2*float(np.quantile(abs(r),1-ALPHA))))
        e=compute_event_lwr_m4(s,None,None,b,d["mileposts"].astype(float),False,h,step_min=1,tier="Moderate",mode="full_lwr")
        compare('1min_no_align_W'+str(h),np.nan_to_num(s[t+h]),b[t+h],s[t],[np.nan_to_num(s[t],nan=60.)]*3,[x[t] for x in e],cal,h,max(1.,2*float(np.quantile(abs(r),1-ALPHA))))
if __name__=='__main__':
    short()
    for direction in 'WE': gw('Tennessee_I24_'+direction)



