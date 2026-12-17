"""Scenario C: kinematic fleet approach with AIS and coastal-radar sensing, 300 episodes per cell."""
import pickle, os, numpy as np
from multiprocessing import Pool
from eng import Params
from runner import make_observer, make_fleet, RES
from kin_m import run_episode_kin
from cfg import SEL, BSPEC
DEF = ['R1', 'IPOMDP', 'SPRT', 'aleph', 'MARL', 'Hedge', 'Late', 'R1-M1', 'R2', 'R2-Mix', 'R1-FE', 'R2-FE', 'R2-FE-C']
BL = ['B0', 'DPP', 'B2', 'B2-MA', 'MARL-B', 'Q']
F = f'{RES}/kin_A.pkl'


def job(a):
    d, b, n, seed = a
    P = Params('A'); rng = np.random.default_rng(seed)
    obs = make_observer(P, SEL[d]); fleet = make_fleet(P, BSPEC[b], SEL[d])
    R = [run_episode_kin(P, obs, fleet, i % 2, rng) for i in range(n)]
    return (d, b, [{k: r[k] for k in ('th', 'ir', 'pk', 'ok', 'ir_eff', 'ws', 'os', 'rs', 'xs', 'ds')} for r in R])


if __name__ == '__main__':
    res = pickle.load(open(F, 'rb')) if os.path.exists(F) else {}
    jobs = [(d, b, 100, 90000 + i * 13 + k + (500 if b in ('MARL-B', 'Q') else 0))
            for i, d in enumerate(DEF) for b in BL for k in range(3) if (d, b) not in res]
    print('kin jobs', len(jobs), flush=True)
    with Pool(2) as p:
        outs = p.map(job, jobs, chunksize=1)
    for d, b, R in outs:
        res.setdefault((d, b), []).extend(R)
    pickle.dump(res, open(F, 'wb')); print('kin done', flush=True)
