from paths import TAB_DIR
"""Ablation table (maritime scenario) from the abl store."""
import pickle, numpy as np
from analysis import store, RES
from store import key_of
st = store('abl')
meta = pickle.load(open(f'{RES}/abl_meta.pkl', 'rb'))
observers, fleets = meta['reds'], meta['blues']
from cfg import SEL


def ir(rs, bs):
    k = key_of(('A', None, {}, rs, bs))
    return np.mean([r['ir'] for r in st[k]['res']])


RN = [('R1', r'\Ok{1} (no meta-level)'), ('R1-FE', r'\Ok{1}\FE{} (full)'),
      ('noepi', r'\quad without epistemic term ($\eta=0$)'), ('noswitch', r'\quad without intent switching ($\rho_\theta=0$)'),
      ('nodecoy', r'\quad without offset persistence ($\varpi=0$)'), ('hard', r'\quad hard switch at audit odds of one'),
      ('rho02', r'\quad planning hazard $\rho=0.02$'), ('rho1', r'\quad planning hazard $\rho=0.1$'),
      ('R1-M1', r'\Ok{1}\MO{} (signature model only)'), ('aleph', r'$\aleph$-IPOMDP (typicality, hard switch)')]
lines = []
V = {}
for k, name in RN:
    v = [ir(observers[k], (b,)) for b in ('B0', 'DPP', 'B2')]
    V[k] = v
    lines.append(name + ' & ' + ' & '.join('%.3f' % x for x in v) + ' & %.3f' % np.mean(v) + r' \\')
lines.append(r'\midrule')
lines.append(r'Fleet variant & \Ok{1} & \Ok{1}\FE & \Ok{2}\FE & \Ok{2}\FE\textsf{-CC} \\')
lines.append(r'\midrule')
BN = [('full', r'\Fk{2} (full, $H_F=2$)'), ('kM0', r'\quad without Dirichlet term ($\kappa_M=0$)'),
      ('lam0', r'\quad without credibility term ($\lambda=0$)'), ('nodec', r'\quad without spoofing'),
      ('H1', r'\quad horizon $H_F=1$')]
for k, name in BN:
    v = [1 - ir(SEL[d], fleets[k]) for d in ('R1', 'R1-FE', 'R2-FE', 'R2-FE-C')]
    V['b_' + k] = v
    lines.append(name + ' & ' + ' & '.join('%.3f' % x for x in v) + r' \\')
open(TAB_DIR + '/tab_abl_rows.tex', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
