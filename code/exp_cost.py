from paths import RES_SIM as RES
import time, numpy as np, pickle
from eng import Params, obs_G, fleet_G, model_R1
from runner import make_observer, make_fleet
from cfg import SEL
P=Params('A'); rng=np.random.default_rng(0)
res={}
def time_obs(name, spec, H, reps=10):
    obs=make_observer(P,spec); obs.H=H; obs.reset(rng)
    # advance a few epochs with honest-like observations
    for t in range(4):
        ar=obs.act(t,2,P.Kr0); obs.observe(t,ar,4)
    ts=[]
    for k in range(reps):
        t0=time.perf_counter(); obs.act(4,2,P.Kr0); ts.append(time.perf_counter()-t0)
    return np.median(ts)
for name in ('R1','R1-M1','R1-FE','R2','R2-FE'):
    for H in (1,2,3,4):
        if name.startswith('R2') and H>3: continue
        reps = 3 if H>=3 else 10
        res[(name,H)]=time_obs(name,SEL[name],H,reps); print(name,H,res[(name,H)],flush=True)
m=model_R1(P)
for H in (1,2,3):
    b=make_fleet(P,('B2',(('H',H),))); b.reset(rng,0)
    ts=[]
    for k in range(3 if H==3 else 10):
        t0=time.perf_counter(); b.act(2,3,2,P.Kd0,P.Kr0); ts.append(time.perf_counter()-t0)
    res[('B2',H)]=np.median(ts); print('B2',H,res[('B2',H)],flush=True)
pickle.dump(res,open(RES + '/cost_A.pkl','wb'))
