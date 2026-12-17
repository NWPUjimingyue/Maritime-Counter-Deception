"""Maritime scenario: test experiments with the validated configurations."""
import sys, pickle, itertools, time, numpy as np
from multiprocessing import Pool
from store import ensure, RES
from cfg import SEL, ORDER, FLEETS, BSPEC, CHEAP, obs_spec

part = sys.argv[1]
t0 = time.time()

if part == 'mainA':
    tasks = [('A', None, {}, SEL[d], BSPEC[b], 500 if b in CHEAP else 300, 50000, False, True)
             for b in FLEETS for d in ORDER]
    ensure('mainA', tasks, seed_from=('main_A',))

elif part == 'chk':
    nm, kw = SEL['R2-FE']
    observers = [(nm, kw + (('chk', m),)) for m in ('H', 'S')]
    observers += [SEL['R1-FE'][:1] + ((SEL['R1-FE'][1] + (('chk', 'C'),)),),
             SEL['R2-Mix'][:1] + ((SEL['R2-Mix'][1] + (('chk', 'C'),)),)]
    tasks = [('A', None, {}, r, BSPEC[b], 500 if b in CHEAP else 300, 50000, False, True)
             for b in ('B0', 'DPP', 'MARL-B', 'B2', 'Q') for r in observers]
    ensure('chk', tasks)

elif part == 'shift':
    D = ['MARL', 'Hedge', 'Late', 'R1-M1', 'R1-FE', 'R2-Mix', 'R2-FE', 'R2-FE-C', 'aleph']
    shifts = {'noise': {'w_sf': 2.25}, 'decoys': {'w_Nd2': 1}, 'doctrine': {'w_beta': 0.75}}
    tasks = [('A', None, kw, SEL[d], BSPEC[b], 200, 86000, False, True)
             for sn, kw in shifts.items() for b in ('B0', 'DPP', 'B2', 'MARL-B', 'Q') for d in D]
    ensure('shift', tasks, seed_from=('misc_shift',))

elif part == 'N':
    D = ['MARL', 'Hedge', 'Late', 'R1', 'R1-M1', 'R1-FE', 'R2-Mix', 'R2-FE', 'R2-FE-C', 'aleph']
    tasks = []
    for N in (3, 9):
        for d in D:
            s = SEL[d] if d != 'MARL' else ('MARL', (('N', N),))
            for b in ('B0', 'B2'):
                tasks.append(('A', N, {}, s, (b,), 300, 85000, False, True))
    ensure('N', tasks, seed_from=('misc_N',))

elif part == 'feint':
    fam = [('feint', (('delay', a), ('depth', b), ('dec_feint', c), ('dec_reveal', d), ('dec_late', e)))
           for a, b, c, d, e in itertools.product((0, 1, 2), (0.5, 1.0), (0, 1), (0, 1), (0, 1))]
    tasks = [('A', None, {}, SEL[d], f, 60, 83000, False, True) for d in ORDER for f in fam]
    ensure('feint', tasks, seed_from=('feint_A',), chunk=60)

elif part == 'lam':
    tasks = [('A', None, {'lam': lam}, SEL[rd], (bt, (('lam', lam),)), 200, 82000, False, True)
             for lam in (0, 0.25, 0.5, 1, 2, 4, 8) for bt in ('B2', 'B2-A') for rd in ('R1', 'R1-FE', 'R2-FE-C')]
    ensure('lam', tasks, seed_from=('lam_A',))

elif part == 'abl':
    from cfg import AUDIT_RHO
    fe = dict(SEL['R1-FE'][1])
    observers = {'R1': ('R1',), 'R1-FE': SEL['R1-FE'], 'R1-M1': SEL['R1-M1'],
            'noepi': ('R1-FE', tuple(fe.items()) + (('eta_on', 0.0),)),
            'noswitch': ('R1-FE', (('rho', fe['rho']), ('rhoth', 0.0))),
            'nodecoy': ('R1-FE', (('rho', fe['rho']), ('rhoth', fe['rhoth']), ('varpi', 0.0))),
            'hard': ('R1-FE', (('rho', AUDIT_RHO), ('rhoth', fe['rhoth']), ('ood', 'meta'))),
            'rho02': ('R1-FE', (('rho', 0.02), ('rhoth', fe['rhoth']))),
            'rho1': ('R1-FE', (('rho', 0.1), ('rhoth', fe['rhoth']))),
            'aleph': SEL['aleph']}
    tasks = [('A', None, {}, s, (b,), 400 if b != 'B2' else 300, 80000, False, True)
             for s in observers.values() for b in ('B0', 'DPP', 'B2')]
    fleets = {'full': ('B2',), 'kM0': ('B2', (('kM', 0.0),)), 'lam0': ('B2', (('lam', 0.0),)),
             'nodec': ('B2', (('use_dec', 0),)), 'H1': ('B2', (('H', 1),))}
    tasks += [('A', None, {}, SEL[rd], s, 300, 81000, False, True)
              for s in fleets.values() for rd in ('R1', 'R1-FE', 'R1-M1', 'R2-FE', 'R2-FE-C')]
    st = ensure('abl', tasks, seed_from=('abl_A',))
    pickle.dump(dict(observers=observers, fleets=fleets), open(f'{RES}/abl_meta.pkl', 'wb'))

elif part == 'nosortie':
    tasks = [('A', None, {'Kr0': 0}, SEL[d], (b,), 300, 88000, False, True)
             for d in ('R1', 'R1-FE', 'R1-M1', 'R2-FE') for b in ('B0', 'DPP', 'B2')]
    ensure('nosortie', tasks, seed_from=('nosortie_A',))

elif part == 'marlseeds':
    from runner import marl_tables
    for s in (2, 3):
        marl_tables('A', None, 10 ** 6, s)
    tasks = []
    for s in (2, 3):
        rs = ('MARL', (('seed', s),))
        for b in ('B0', 'DPP', 'B2', 'Q'):
            tasks.append(('A', None, {}, rs, BSPEC[b], 300, 127000, False, True))
        tasks.append(('A', None, {}, rs, ('MARL-B', (('seed', s),)), 300, 127000, False, True))
    ensure('marlseeds', tasks)

print(part, 'done in %.0f s' % (time.time() - t0), flush=True)
