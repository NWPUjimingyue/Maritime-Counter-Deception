"""False-alarm probability of the certified audit (alpha = 0.1) on honest fleets that depart from the model on
which it was certified: shifted conditions (store shift) and the kinematic Scenario C (kin_A.pkl)."""
import pickle, numpy as np
from eng import Params
from det_sim import stream_stats
from analysis import store, cell, RES
from cfg import SEL, AUDIT_RHO
P = Params('A'); T = P.T
RT = dict(SEL['R1-FE'][1])['rhoth']
Ra = ((1 - AUDIT_RHO) ** (-T) - 1) / 0.1; thr = Ra / (1 + Ra)


def fa(res):
    for r in res:
        r.setdefault('nu', None)
    st = stream_stats(P, res, AUDIT_RHO, RT)
    return np.mean([s['mu'].max() >= thr for s in st]), len(st)


out = {}
SS = store('shift')
for sn, kw in {'noise': {'w_sf': 2.25}, 'spoofing': {'w_Nd2': 1}, 'doctrine': {'w_beta': 0.75}}.items():
    out[sn] = fa(cell(SS, 'A', 'R1-FE', 'B0', pkw=kw)['res'])
K = pickle.load(open(f'{RES}/kin_A.pkl', 'rb'))
out['kin'] = fa(K[('R1-FE', 'B0')])
out['A'] = fa(cell(store('mainA'), 'A', 'R1-FE', 'B0')['res'])
print(out)
pickle.dump(out, open(f'{RES}/cert_shift.pkl', 'wb'))
