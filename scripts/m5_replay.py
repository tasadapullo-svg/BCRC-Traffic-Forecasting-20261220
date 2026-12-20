from m5 import *
import hashlib
C.mkdir(exist_ok=True,parents=True)
for g in [1,5]:
    z=data(g)
    for name in ['GW','DL']:
        net=model(g,name,z)
        net.load_state_dict(torch.load(D/f'{name}{g}.pt',map_location=dev,weights_only=True))
        x=inputs(z,g)
        for k in [2,3]:
            t=np.flatnonzero(z['split']==k)[11:-60//g]
            q=pred(net,x,t)
            path=C/f'{name}{g}_{k}.npz'
            if path.exists():
                old=np.load(path)
                assert np.array_equal(old['t'],t) and np.array_equal(old['q'],q)
            else:np.savez(path,t=t,q=q)
            print(path.name,hashlib.sha256(q.tobytes()).hexdigest(),flush=True)
