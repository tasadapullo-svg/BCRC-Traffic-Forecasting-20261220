from pathlib import Path
import os,sys,copy
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from c04_stgnn_regime_collapse_gate import GraphWaveNet
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'results_step4_final_package'))
from m4_obs_aware_core import QuantileDLinear
D=R/'results_m5'
C=R/'generated/m5'
H=np.array([5,10,15,30,60])
dev='cuda' if torch.cuda.is_available() else 'cpu'
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
def data(g):
    return dict(np.load(R/f'results_m5_1/i24w_{g}min.npz'))
def model(g,name,z):
    if name=='DL':return QuantileDLinear(50,out_horizons=5).to(dev)
    a=np.exp(-np.abs(np.subtract.outer(z['mileposts'],z['mileposts']))/.6)
    supports=[torch.tensor(b/b.sum(0),device=dev,dtype=torch.float32) for b in [np.triu(a),np.tril(a)]]
    return GraphWaveNet(50,out_horizons=15,channels=16,supports=supports).to(dev)
def inputs(z,g):
    v=z['speed']
    m=np.isfinite(v)
    t=np.arange(1,len(v)+1)[:,None]*g*np.pi/720
    x=np.stack([np.where(m,(v-55)/20,0),m,np.sin(t)+np.zeros_like(v),np.cos(t)+np.zeros_like(v)],1)
    return torch.tensor(x,dtype=torch.float32,device=dev).unfold(0,12,1)
def pred(net,x,t):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(x[i-11]).reshape(-1,5,3,50).sort(2).values for i in np.array_split(t,(len(t)+127)//128)]).cpu().numpy()*20+55
def fit(g,name):
    torch.manual_seed(42)
    z=data(g)
    x=inputs(z,g)
    v=z['speed']
    net=model(g,name,z)
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    sp=z['split']
    def times(k):
        a=np.flatnonzero(sp==k)
        return a[11:-60//g]
    tr,va=times(0),times(1)
    rng=np.random.default_rng(42)
    best=float('inf')
    levels=torch.tensor([.05,.5,.95],device=dev)[:,None]
    y=torch.tensor((v-55)/20,device=dev)
    log=[]
    for ep in range(10):
        net.train()
        for i in np.array_split(rng.permutation(tr),max(1,len(tr)//128)):
            q=net(x[i-11]).reshape(-1,5,3,50)
            target=y[i[:,None]+H//g]
            mask=torch.isfinite(target)
            err=target.nan_to_num()[:,:,None]-q
            loss=(torch.maximum(levels*err,(levels-1)*err)*mask[:,:,None]).sum()/mask.sum().clamp_min(1)/3
            opt.zero_grad();loss.backward();opt.step()
        forecasts=pred(net,x,va)
        truth=v[va[:,None]+H//g]
        err=truth[:,:,None]-forecasts
        lev=np.array([.05,.5,.95])[:,None]
        val=np.nanmean(np.maximum(lev*err,(lev-1)*err))
        log.append(val)
        if val<best:
            state=copy.deepcopy(net.state_dict());best=val
        print(g,name,ep,round(val,4),flush=True)
    net.load_state_dict(state)
    torch.save(state,D/f'{name}{g}.pt')
    np.savetxt(D/f'{name}{g}_validation.csv',log,header='pinball_mph',comments='')
    for k in [2,3]:
        t=times(k)
        np.savez(C/f'{name}{g}_{k}.npz',t=t,q=pred(net,x,t))
if __name__=='__main__':
    C.mkdir(parents=True,exist_ok=True);D.mkdir(exist_ok=True)
    for g in [1,5]:
        for name in ['GW','DL']:fit(g,name)
