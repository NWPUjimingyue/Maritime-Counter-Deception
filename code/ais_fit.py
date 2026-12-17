from paths import RES_AIS
import numpy as np, pickle, itertools, time
from ais_models import CountModel, run_filters, NO
D = pickle.load(open(RES_AIS + '/ais_prep.pkl','rb'))
nz = int(max(max(t['z'].max() for t in D[s]) for s in ('tr','va','te')))+1
nb = int(max(max(t['blk'].max() for t in D[s]) for s in ('tr','va','te')))+1
t0=time.time()
cm = CountModel(D['tr'], nz, nb)
print('count %.1fs'%(time.time()-t0))
va = D['va'][::3]
best=None
for a1,a2,x1,x2 in itertools.product((2.,5.,20.),(5.,20.),(0.4,0.6,0.8,1.0),(0.3,0.5,0.7,0.9)):
    cm.set(a1,a2,x1,x2)
    nll = np.mean(np.concatenate([run_filters(cm,t)['nll0'] for t in va]))
    if best is None or nll<best[0]: best=(nll,a1,a2,x1,x2)
print('best', best, 'fit total %.1fs'%(time.time()-t0))
pickle.dump(dict(nz=nz,nb=nb,best=best), open(RES_AIS + '/ais_fit.pkl','wb'))
