"""Tables from the result stores (second revision)."""
import pickle, numpy as np
from cfg import SEL, ORDER, FLEETS, BSPEC, obs_spec
from paths import RES_SIM as RES
CLASSES = {'honest': ['B0'], 'misleading': ['DPP', 'B1', 'B2', 'B2-MA'], 'ambiguity': ['B2-A', 'Q'], 'learned': ['MARL-B']}


def store(name):
    return pickle.load(open(f'{RES}/store_{name}.pkl', 'rb'))


def key(scen, N, pkw, rs, bs):
    return (scen, N, tuple(sorted(pkw.items())), str(rs), str(bs))


def cell(st, scen, d, b, N=None, pkw=None, bspec=None):
    pkw = pkw or {}
    k = key(scen, N, pkw, obs_spec(d, scen) if d in SEL else d, bspec if bspec is not None else BSPEC[b])
    if k not in st:
        return None
    rs = st[k]['res']
    ir = np.array([r['ir'] for r in rs]); pk = np.array([r['pk'] for r in rs])
    return dict(ir=ir.mean(), hw=1.96 * ir.std(ddof=1) / np.sqrt(len(ir)), pk=pk.mean(), n=len(ir), irs=ir,
                sorties=np.mean([np.sum(r['rs']) for r in rs]), dec=np.mean([r['cover'] < 0.5 for r in rs]),
                secs=st[k]['secs'] / len(ir), res=rs)


def table(st, scen='A', D=ORDER, B=FLEETS, N=None, pkw=None):
    T = {}
    for d in D:
        for b in B:
            c = cell(st, scen, d, b, N, pkw)
            if c is not None:
                T[(d, b)] = c
    return T


def summary(T, d, B=FLEETS):
    v = {b: T[(d, b)]['ir'] for b in B if (d, b) in T}
    cls = [np.mean([v[b] for b in bs if b in v]) for bs in CLASSES.values() if any(b in v for b in bs)]
    return dict(mean=np.mean(list(v.values())), cmean=np.mean(cls), worst=min(v.values()),
                argworst=min(v, key=v.get))


def diff_ci(a, b):
    """mean difference and 95% half-width (Welch) of two independent samples"""
    d = a.mean() - b.mean()
    hw = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, hw
