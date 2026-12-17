import pickle, numpy as np
from eng import Params
from det_sim import stream_stats, alarm, delay_curve
from cfg import AUDIT_RHO
from paths import RES_SIM as RES
P = Params('A')
S = pickle.load(open(f'{RES}/streams_A.pkl', 'rb'))
by = {}
from agents import cutover
for k, v in S.items():
    by[eval(k[4])[0]] = v['res']
    for r in v['res']:
        r['nu'] = cutover(P, r['xs'], r['th'])
from cfg import SEL
RT = dict(SEL['R1-FE'][1])['rhoth']      # switch rate of the selected O1-FE
out = {}
out['B0'] = stream_stats(P, by['B0'], AUDIT_RHO, RT, theory=False)
for b in ('B2', 'B2-A', 'B1', 'DPP'):
    out[b] = stream_stats(P, by[b], AUDIT_RHO, RT, theory=True)
# alarm thresholds: certified and empirical-FA matched
T = P.T
res = {}
for key in ('mu', 'cusum', 'muU', 'esurp', 'typ'):
    mx = np.array([s[key].max() for s in out['B0']])
    thrs = np.unique(np.concatenate([np.quantile(mx, np.linspace(0.5, 1, 120)), [mx.max() + 1e-9]]))
    res[key] = {b: delay_curve(out['B0'], out[b], key, thrs, P) for b in ('B2', 'B2-A', 'B1', 'DPP')}


def at_fa(curve, fa):
    ok = curve[:, 1] <= fa + 1e-12
    if not ok.any():
        return (np.nan, np.nan, np.nan)
    i = np.flatnonzero(ok)[0]   # thresholds ascending -> first with FA<=fa is the most sensitive
    return curve[i, 1], curve[i, 2], curve[i, 3]


tab = {}
for fa in (0.01, 0.05, 0.10):
    for key in res:
        tab[(fa, key)] = {b: at_fa(res[key][b], fa) for b in res[key]}
        print(fa, key, {b: tuple(np.round(v, 3)) for b, v in tab[(fa, key)].items()})
# certified thresholds on the audit posterior
cert = {}
for alpha in (0.01, 0.05, 0.10):
    Ra = ((1 - AUDIT_RHO) ** (-T) - 1) / alpha
    th = Ra / (1 + Ra)
    fa = np.mean([s['mu'].max() >= th for s in out['B0']])
    dl = delay_curve(out['B0'], out['B2'], 'mu', [th], P)[0]
    cert[alpha] = dict(Ra=Ra, fa=fa, delay=dl[2], timely=dl[3])
    print('certified', alpha, cert[alpha])
# FA vs hazard (bound check) at R_a = 1
fa_rho = []
for rho in (0.003, 0.01, 0.02, 0.05, 0.1):
    st = stream_stats(P, by['B0'][:1500], rho, RT)
    fa = np.mean([s['mu'].max() >= 0.5 for s in st])
    fa_rho.append((rho, fa, min(1, (1 - rho) ** (-T) - 1)))
print('fa vs rho', fa_rho)
pickle.dump(dict(out={b: out[b] for b in out}, res=res, tab=tab, cert=cert, fa_rho=fa_rho),
            open(f'{RES}/det_A.pkl', 'wb'))
