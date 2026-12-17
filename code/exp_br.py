"""Trained adversaries against frozen observers (Scenario A)."""
import pickle, sys, os, time, numpy as np
from multiprocessing import Pool
from eng import Params
from runner import make_observer, marl_tables, RES
from br import train_br, FleetBR
from agents import run_episode
from cfg import SEL

EP = 30000
D = ['R2-FE', 'R2-FE-C', 'R2-Mix', 'R2', 'Late', 'MARL', 'R1-M1', 'R1-FE', 'R1', 'R0', 'IPOMDP', 'SPRT', 'aleph', 'Hedge', 'R2-FE-CA']


def job(d):
    f = f'{RES}/br_{d}.pkl'
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    P = Params('A')
    QR, QB = marl_tables('A', None)
    obs = make_observer(P, SEL[d])
    t0 = time.time()
    Q, curve = train_br(P, obs, EP, 126000 + D.index(d), QB)
    rng = np.random.default_rng(126500)
    fleet = FleetBR(P, Q)
    R = [run_episode(P, obs, fleet, i % 2, rng) for i in range(300)]
    out = dict(d=d, Q=Q, curve=curve, ir=np.array([r['ir'] for r in R]), pk=np.array([r['pk'] for r in R]),
               secs=time.time() - t0)
    pickle.dump(out, open(f, 'wb'))
    print(d, 'BR ir %.3f' % out['ir'].mean(), '%.0f s' % out['secs'], flush=True)
    return out


if __name__ == '__main__':
    with Pool(2) as p:
        p.map(job, D, chunksize=1)
    print('br done', flush=True)
