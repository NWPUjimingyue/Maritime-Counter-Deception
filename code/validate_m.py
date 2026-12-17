"""Hyperparameter selection on the validation opponents F0 (honest) and DPP only (200 episodes each,
seeds disjoint from all test runs). Writes the selected configuration of every observer family."""
import json, numpy as np
from store import ensure, get, RES
from runner import summ

G = {}
G['R1-FE'] = [('R1-FE', (('rho', r), ('rhoth', t))) for r in (0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8)
              for t in (0.05, 0.1, 0.2)]
G['R2-FE'] = [('R2-FE', (('rho', r), ('rhoth', t))) for r in (0.01, 0.03, 0.1, 0.2, 0.4)
              for t in (0.02, 0.05, 0.1, 0.2)]
G['R2-FE'] += [('R2-FE', (('rho', r), ('rhoth', t))) for r in (0.03, 0.1, 0.2, 0.4) for t in (0.005, 0.01)]
G['R1-M1'] = [('R1-M1', (('rhoth', t),)) for t in (0.02, 0.05, 0.1, 0.2)]
G['R2-Mix'] = [('R2-Mix', (('pi0', p),)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)]
G['aleph'] = [('aleph', (('delta', d),)) for d in (0.1, 0.15, 0.25, 0.35, 0.45, 0.55, 0.7)]
G['SPRT'] = [('sprt', (('par', e),)) for e in (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.45)]
G['Late'] = [('late', (('par', tc),)) for tc in (5, 6, 7, 8, 9)]
OPP = (('B0',), ('DPP',))

if __name__ == '__main__':
    tasks = [('A', None, {}, s, b, 200, 1000, False, True) for fam in G.values() for s in fam for b in OPP]
    st = ensure('validate', tasks)
    sel, tab = {}, {}
    for fam, specs in G.items():
        best = None
        for s in specs:
            v = [summ(get(st, 'A', None, {}, s, b))['ir'] for b in OPP]
            tab[str(s)] = v
            if best is None or np.mean(v) > best[0] + 1e-12:
                best = (float(np.mean(v)), s)
        sel[fam] = best[1]
        print(fam, best, flush=True)
    json.dump({k: [v[0], [list(p) for p in v[1]]] for k, v in sel.items()}, open(f'{RES}/selected.json', 'w'),
              indent=1)
    json.dump(tab, open(f'{RES}/validate_table.json', 'w'))
