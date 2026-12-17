# Selected configurations: written by validate_m.py (maritime scenario), defaults below are placeholders
import json, os
SEL = {
 'R0': ('R0',), 'IPOMDP': ('IPOMDP',), 'SPRT': ('sprt', (('par', 0.45),)), 'aleph': ('aleph', (('delta', 0.25),)),
 'MARL': ('MARL',), 'Hedge': ('hedge',), 'Late': ('late', (('par', 9),)), 'R1': ('R1',),
 'R1-M1': ('R1-M1', (('rhoth', 0.1),)), 'R1-FE': ('R1-FE', (('rho', 0.8), ('rhoth', 0.1))),
 'R2': ('R2',), 'R2-Mix': ('R2-Mix', (('pi0', 0.25),)),
 'R2-FE': ('R2-FE', (('rho', 0.2), ('rhoth', 0.02))),
 'R2-FE-C': ('R2-FE', (('rho', 0.2), ('rhoth', 0.02), ('chk', 'C'))),
}
from paths import RES_SIM as _RS
_f = _RS + '/selected.json'
if os.path.exists(_f):
    for _k, (_n, _kw) in json.load(open(_f)).items():
        SEL[_k] = (_n, tuple(tuple(p) for p in _kw))
    SEL['R2-FE-C'] = SEL['R2-FE'][:1] + ((SEL['R2-FE'][1] + (('chk', 'C'),)),)
# commitment check plus audit agreement: balanced allocation while the level-2 and audit beliefs disagree
SEL['R2-FE-CA'] = SEL['R2-FE-C'][:1] + ((SEL['R2-FE-C'][1] + (('gate', 2),)),)
ORDER = ['R0', 'IPOMDP', 'SPRT', 'aleph', 'MARL', 'Hedge', 'Late', 'R1', 'R1-M1', 'R2', 'R2-Mix', 'R1-FE', 'R2-FE',
         'R2-FE-C', 'R2-FE-CA']
FLEETS = ['B0', 'DPP', 'MARL-B', 'B1', 'B2', 'B2-A', 'B2-MA', 'Q']
BSPEC = {'B0': ('B0',), 'DPP': ('DPP',), 'MARL-B': ('MARL-B',), 'B1': ('B1',), 'B2': ('B2',), 'B2-A': ('B2-A',),
         'B2-MA': ('B2-MA',), 'Q': ('B2-A', (('lam', 0),))}
CHEAP = ('B0', 'DPP', 'MARL-B')
AUDIT_RHO = 0.01


def obs_spec(d, scen='A'):
    if d == 'Late' and scen == 'B':
        return ('late', (('par', 11),))      # t_c = T - 1
    return SEL[d]
