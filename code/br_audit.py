"""Certified audit (alpha = 0.1) on episodes of the trained adversary against the frozen O2-FE-CC, and its
lateral trajectories."""
import pickle, numpy as np
from eng import Params
from runner import make_observer, RES
from br import FleetBR
from agents import run_episode
from det_sim import stream_stats
from cfg import SEL, AUDIT_RHO
P = Params('A'); T = P.T
d = 'R2-FE-C'
B = pickle.load(open(f'{RES}/br_{d}.pkl', 'rb'))
obs = make_observer(P, SEL[d]); fleet = FleetBR(P, B['Q'])
rng = np.random.default_rng(126500)
R = [run_episode(P, obs, fleet, i % 2, rng) for i in range(300)]
for r in R:
    r.setdefault('nu', None)
st = stream_stats(P, R, AUDIT_RHO, dict(SEL['R1-FE'][1])['rhoth'])
Ra = ((1 - AUDIT_RHO) ** (-T) - 1) / 0.1; thr = Ra / (1 + Ra)
ep = [np.flatnonzero(s['mu'] >= thr) for s in st]
flag = np.mean([e.size > 0 for e in ep]); timely = np.mean([e.size > 0 and e[0] + 1 <= T - 2 for e in ep])
ir = np.mean([r['ir'] for r in R])
xs = np.array([r['xs'] if r['th'] == 1 else (P.X - 1) - np.array(r['xs']) for r in R])   # mirrored: true zone at bin 7
print('ir %.3f flag %.3f timely %.3f' % (ir, flag, timely))
print('median mirrored path', np.median(xs, 0))
from collections import Counter
print(Counter(tuple(x) for x in xs).most_common(4))
pickle.dump(dict(flag=flag, timely=timely, ir=ir, xs=xs), open(f'{RES}/br_audit.pkl', 'wb'))
