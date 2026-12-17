"""Third ESWA revision: exploitability (agreement gate, cross-play), commitment-check controls,
epistemic value, extra MARL seeds and two sensitivity settings (maritime Scenario A)."""
import sys, os, pickle, time, numpy as np
from store import ensure, RES
from cfg import SEL, ORDER, BSPEC, CHEAP

part = sys.argv[1]
t0 = time.time()
P1 = 1          # one worker process per driver; two drivers run side by side


def spec_plus(d, *extra):
    n, kw = SEL[d]
    return (n, kw + tuple(extra))


if part == 'brA':
    from exp_br import job
    job('R2-FE-CA')

elif part == 'new':
    # main-table cells and open-loop decoys for the new observer only (stores keep every older cell)
    tasks = [('A', None, {}, SEL['R2-FE-CA'], BSPEC[b], 500 if b in CHEAP else 300, 50000, False, True)
             for b in ('B0', 'DPP', 'MARL-B', 'B1', 'B2', 'B2-A', 'B2-MA', 'Q')]
    ensure('mainA', tasks, procs=P1)
    import itertools
    fam = [('feint', (('delay', a), ('depth', b), ('dec_feint', c), ('dec_reveal', dd), ('dec_late', e)))
           for a, b, c, dd, e in itertools.product((0, 1, 2), (0.5, 1.0), (0, 1), (0, 1), (0, 1))]
    ensure('feint', [('A', None, {}, SEL['R2-FE-CA'], f, 60, 83000, False, True) for f in fam], procs=P1, chunk=60)

elif part == 'misc':
    F5 = ('B0', 'DPP', 'MARL-B', 'B2', 'Q')
    observers = [spec_plus('R2-FE', ('chk', 'E')), spec_plus('R2-FE', ('chk', 'EC')), spec_plus('R2-FE', ('gate', 2))]
    ensure('chk', [('A', None, {}, r, BSPEC[b], 500 if b in CHEAP else 300, 50000, False, True)
                   for b in F5 for r in observers], procs=P1)
    # break-even rule without inspection flights
    ensure('nosortie', [('A', None, {'Kr0': 0}, r, BSPEC[b], 300, 88000, False, True)
                        for r in (SEL['R2-FE'], spec_plus('R2-FE', ('chk', 'H'))) for b in ('B0', 'DPP', 'B2', 'Q')],
           procs=P1)
    # extra MARL training seeds against the remaining planned fleets
    ensure('marlseeds', [('A', None, {}, ('MARL', (('seed', s),)), BSPEC[b], 300, 127000, False, True)
                         for s in (2, 3) for b in ('B1', 'B2-A', 'B2-MA')], procs=P1)
    # epistemic term at the nominal and at a high flight cost
    fe = SEL['R1-FE']
    observers = [fe, spec_plus('R1-FE', ('eta_on', 0.0))]
    ensure('epi', [('A', None, {'cr': cr}, r, BSPEC[b], 300, 89000, False, True)
                   for cr in (0.05, 0.3) for r in observers for b in ('B0', 'B2', 'Q')], procs=P1)

elif part == 'xplay':
    from eng import Params
    from runner import make_observer
    from br import FleetBR
    from agents import run_episode
    D = [d for d in ORDER if os.path.exists(f'{RES}/br_{d}.pkl')]
    Q = {d: pickle.load(open(f'{RES}/br_{d}.pkl', 'rb'))['Q'] for d in D}
    f = f'{RES}/crossplay.pkl'
    M = pickle.load(open(f, 'rb')) if os.path.exists(f) else {}
    P = Params('A')
    n = 150
    for i, d in enumerate(ORDER):
        obs = make_observer(P, SEL[d])
        for j, c in enumerate(D):
            if (d, c) in M:
                continue
            rng = np.random.default_rng(131000 + j)
            fleet = FleetBR(P, Q[c])
            M[(d, c)] = np.array([run_episode(P, obs, fleet, k % 2, rng)['ir'] for k in range(n)])
        pickle.dump(M, open(f, 'wb'))
        print('xplay', d, '%.0f s' % (time.time() - t0), flush=True)

elif part == 'sens':
    from eng import Params
    from runner import marl_sens
    S = {'pid05': {'pid': 0.05}, 'phi1540': {'phif': 0.15, 'phil': 0.40}}
    for tag, kw in S.items():
        marl_sens(Params('A', **kw), tag)
    tasks = []
    for tag, kw in S.items():
        observers = [('MARL', (('sens', tag),)), SEL['Late'], SEL['R1-FE'], SEL['R2-FE-C'], SEL['R2-FE-CA']]
        fleets = [BSPEC['B0'], BSPEC['DPP'], BSPEC['B2'], BSPEC['Q'], ('MARL-B', (('sens', tag),))]
        tasks += [('A', None, kw, r, b, 150, 90000, False, True) for r in observers for b in fleets]
    ensure('sens', tasks, procs=P1, chunk=150)

elif part == 'robx':
    # robustness runs of the new observer: shifted conditions, fleet sizes and the kinematic scenario
    d = 'R2-FE-CA'
    shifts = {'noise': {'w_sf': 2.25}, 'decoys': {'w_Nd2': 1}, 'doctrine': {'w_beta': 0.75}}
    ensure('shift', [('A', None, kw, SEL[d], BSPEC[b], 200, 86000, False, True)
                     for kw in shifts.values() for b in ('B0', 'DPP', 'B2', 'MARL-B', 'Q')], procs=P1)
    ensure('N', [('A', N, {}, SEL[d], (b,), 300, 85000, False, True) for N in (3, 9) for b in ('B0', 'B2')], procs=P1)
    from exp_kin_m import job as kjob, F as KF
    res = pickle.load(open(KF, 'rb'))
    i = 13
    for b in ['B0', 'DPP', 'B2', 'B2-MA', 'MARL-B', 'Q']:
        if (d, b) in res:
            continue
        for k in range(3):
            _, _, R = kjob((d, b, 100, 90000 + i * 13 + k + (500 if b in ('MARL-B', 'Q') else 0)))
            res.setdefault((d, b), []).extend(R)
        res2 = pickle.load(open(KF, 'rb')); res2[(d, b)] = res[(d, b)]
        pickle.dump(res2, open(KF, 'wb'))
        print('kin', d, b, '%.0f s' % (time.time() - t0), flush=True)

print(part, 'done in %.0f s' % (time.time() - t0), flush=True)
