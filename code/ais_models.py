"""Counting-based destination model of AIS traffic, enlarged model, exact two-level filter and detectors."""
import numpy as np, pickle
from ais_prep import NSEC, NSPD

NO = NSEC * NSPD
NTH = 6


class CountModel:
    def __init__(self, tr, nz, nb, a1=5.0, a2=20.0, xi1=0.6, xi2=0.7):
        self.nz, self.nb = nz, nb
        n = np.zeros((NTH, nz, NO))
        nbk = np.zeros((NTH, nb, NO))
        m = np.ones((NO, NO))
        st = np.ones((nb, NTH))
        zb = np.zeros(nz, dtype=int)
        for t in tr:
            th, z, o, b = t['dest'], t['z'], t['o'], t['blk']
            np.add.at(n, (th, z[:-1], o[1:]), 1)
            np.add.at(nbk, (th, b[:-1], o[1:]), 1)
            np.add.at(m, (o[:-1], o[1:]), 1)
            st[b[0], th] += 1
            zb[z] = b
        self.n, self.nbk, self.zb = n, nbk, zb
        self.Q = m / m.sum(1, keepdims=True)
        g = nbk.sum(1) + 1.0 / NO
        self.Pg = g / g.sum(1, keepdims=True)
        self.st = st / st.sum(1, keepdims=True)          # prior over destinations given start block
        self.loc = self.st                                 # location prior used for switch targets
        self.set(a1, a2, xi1, xi2)

    def set(self, a1, a2, xi1, xi2):
        self.a1, self.a2, self.xi1, self.xi2 = a1, a2, xi1, xi2
        Pb = (self.nbk + a2 * self.Pg[:, None, :]) / (self.nbk.sum(2, keepdims=True) + a2)
        self.Pb = Pb
        Pz = (self.n + a1 * Pb[:, self.zb, :]) / (self.n.sum(2, keepdims=True) + a1)
        self.logPz = np.log(Pz)

    def emis(self, z_prev, o_prev):
        """full predictive table p_th(o | z_prev, o_prev): (NTH, NO)"""
        lg = self.xi1 * self.logPz[:, z_prev, :] + self.xi2 * np.log(self.Q[o_prev])[None, :]
        lg -= lg.max(1, keepdims=True)
        p = np.exp(lg)
        return p / p.sum(1, keepdims=True)


def run_filters(cm, tr, rho=1e-3, rhoth=0.1, full=False):
    """M0 (static intent), M1 (switching intent) and exact two-level filter on one track.
    Returns per-step arrays for steps k=1..n-1 (observation o_k)."""
    z, o, b = tr['z'], tr['o'], tr['blk']
    n = len(o)
    pri = cm.st[b[0]]
    b0 = pri.copy()                   # M0 posterior
    b1 = pri.copy()                   # M1-only posterior (parallel)
    J = np.concatenate([pri, np.zeros(NTH)])   # joint (m,th): first NTH m=0
    out = {k: np.zeros(n - 1) for k in ('nll0', 'nll1', 'nllJ', 'llr', 'llr_par', 'mu', 'ent0', 'surp0')}
    out['b0'] = np.zeros((n, NTH)); out['b1'] = np.zeros((n, NTH)); out['bJ'] = np.zeros((n, NTH))
    out['b0'][0] = b0; out['b1'][0] = b1; out['bJ'][0] = pri
    for k in range(1, n):
        E = cm.emis(z[k - 1], o[k - 1])          # (NTH, NO)
        loc = cm.loc[b[k - 1]]
        # M0
        p0 = b0 @ E
        e0 = E[:, o[k]]
        out['surp0'][k - 1] = -np.log(p0[o[k]])
        out['ent0'][k - 1] = -(p0 * np.log(p0)).sum()
        out['nll0'][k - 1] = -np.log(p0[o[k]])
        b0 = b0 * e0; b0 /= b0.sum()
        # M1 parallel
        b1p = (1 - rhoth) * b1 + rhoth * loc
        p1 = b1p @ E
        out['nll1'][k - 1] = -np.log(p1[o[k]])
        out['llr_par'][k - 1] = np.log(p1[o[k]]) - out['nll0'][k - 1] * -1 if False else np.log(p1[o[k]]) - np.log(p0[o[k]])
        b1 = b1p * e0; b1 /= b1.sum()
        # exact two-level
        J0, J1 = J[:NTH], J[NTH:]
        J1n = (1 - rhoth) * J1 + rhoth * loc * J1.sum()
        sw = rho * J0
        J1n = J1n + (1 - rhoth) * sw + rhoth * loc * sw.sum()
        J0n = (1 - rho) * J0
        m0, m1 = J0n.sum(), J1n.sum()
        q0 = (J0n @ e0) / m0
        q1 = (J1n @ e0) / m1 if m1 > 0 else q0
        out['llr'][k - 1] = np.log(q1) - np.log(q0)
        out['nllJ'][k - 1] = -np.log(J0n @ e0 + J1n @ e0)
        J = np.concatenate([J0n * e0, J1n * e0]); J /= J.sum()
        out['mu'][k - 1] = J[NTH:].sum()
        out['b0'][k] = b0; out['b1'][k] = b1; out['bJ'][k] = J[:NTH] + J[NTH:]
    return out


def det_stats(f, kcus=0.0):
    """alarm statistics, one value per step (higher = more anomalous)"""
    s = {}
    s['meta'] = f['mu']
    w = 0.0
    cs = np.zeros_like(f['llr_par'])
    for k, l in enumerate(f['llr_par']):
        w = max(0.0, w + l)
        cs[k] = w
    s['cusum'] = cs
    S, Hh = np.cumsum(f['surp0']), np.cumsum(f['ent0'])
    s['typ'] = np.abs(S - Hh) / np.maximum(Hh, 1e-9)
    s['typ'][:2] = 0.0
    w = 0.0
    es = np.zeros_like(S)
    for k in range(len(S)):
        w = max(0.0, w + f['surp0'][k] - f['ent0'][k])
        es[k] = w
    s['surp'] = es
    return s


def first_alarm(stat, thr):
    idx = np.flatnonzero(stat >= thr)
    return int(idx[0]) + 1 if idx.size else None   # observation index k (1-based step)
