"""Discrete maritime surveillance game: tables, generic HMM observer planner, vessel planner,
exact two-level (meta) filter. All heavy kernels are numba-jitted."""
import numpy as np
from numba import njit
from scipy.stats import norm, binom

NA_O = 10   # observer actions (v in -2..2) x (r in 0,1)
NA_F = 9    # fleet actions (u in -1..1) x (d in -1..1)


class Params:
    def __init__(self, scen='A', N=None, **kw):
        # maritime surveillance: a fleet of N vessels (N_a fishing vessels, N_d support vessels that
        # transmit spoofed AIS positions) approaches a coast with two protected zones
        d = dict(X=9, xs=(1, 7), T=10, E=4, N=6, Lstar=2, sf=1.5, sn=0.5, sr=0.3, pid=0.15,
                 beta=1.5, W=4, vbar=2, Kr0=2, tr=4, phi0=0.05, phif=0.25, phil=0.55)
        d.update(dict(cr=0.05, cd=0.03, gR=12.0, gB=12.0, wR=1.0, wB=1.0, eta=1.0, kM=0.3, kA=0.0,
                      lam=0.5, bmin=0.01, rho=0.02, rhoth=0.1, varpi=0.7, HR=2, HB=2, HN=1, pmin=1e-3,
                      Np=20))
        if N is not None:
            d['N'] = N
        d.update(kw)
        self.__dict__.update(d)
        self._kw = dict(kw)
        self.scen = scen
        self.Nd = int(round(self.N / 3.0))
        self.Na = self.N - self.Nd
        self.Kd0 = self.Nd * (2 if d.get('Nd2', 0) else 1)
        self.x0 = (self.X - 1) // 2
        self.build()

    def build(self):
        X, T, E, W = self.X, self.T, self.E, self.W
        # observation likelihoods Z[k,r,xa,o] for observation epoch k
        Z = np.zeros((T + 1, 2, X, X))
        for k in range(T + 1):
            for r in range(2):
                s = self.sr if r == 1 else self.sf + (self.sn - self.sf) * k / T
                for xa in range(X):
                    edges = (np.arange(X + 1) - 0.5 - xa) / s
                    c = norm.cdf(edges)
                    c[0], c[-1] = 0.0, 1.0
                    Z[k, r, xa] = np.diff(c)
        self.Z = Z
        pdec = np.array([self.pid, 1 - 2 * self.pid, self.pid])
        self.pdec = pdec
        Zb = np.zeros_like(Z)
        for k in range(T + 1):
            for x in range(X):
                for di, dd in enumerate((-1, 0, 1)):
                    Zb[k, 0, x] += pdec[di] * Z[k, 0, min(max(x + dd, 0), X - 1)]
                Zb[k, 1, x] = Z[k, 1, x]
        self.Zb = Zb
        # interdiction hazard chi[j,w,th] (patrol effort w at zone 0 / W-w at zone 1)
        chi = np.zeros((T + 1, W + 1, 2))
        phib = np.zeros(T + 1)
        win = np.zeros(T + 1, dtype=np.int64)
        for i, j in enumerate(range(T - E + 1, T + 1)):
            win[j] = 1
            phib[j] = self.phif + (self.phil - self.phif) * (i / (E - 1) if E > 1 else 1.0)
        for j in range(T + 1):
            if win[j]:
                for w in range(W + 1):
                    for th in range(2):
                        c = w / W if th == 0 else 1 - w / W
                        phi = self.phi0 + (phib[j] - self.phi0) * c
                        chi[j, w, th] = -np.log(1 - phi)
        self.chi, self.win, self.phib = chi, win, phib
        # reach-admissible moves adm[t,th,x,ui]
        adm = np.zeros((T + 1, 2, X, 3), dtype=np.int64)
        for t in range(T):
            for th in range(2):
                for x in range(X):
                    for ui, u in enumerate((-1, 0, 1)):
                        xn = x + u
                        if 0 <= xn < X and max(abs(xn - self.xs[th]) - 1, 0) <= T - t - 1:
                            adm[t, th, x, ui] = 1
        self.adm = adm
        # honest transitions T0[t,th,x,x']
        T0 = np.zeros((T + 1, 2, X, X))
        for t in range(T + 1):
            for th in range(2):
                for x in range(X):
                    wts = np.zeros(3)
                    for ui, u in enumerate((-1, 0, 1)):
                        if t < T and adm[t, th, x, ui]:
                            wts[ui] = np.exp(-self.beta * abs(x + u - self.xs[th]))
                    if wts.sum() == 0:  # infeasible state: move towards target
                        u = int(np.sign(self.xs[th] - x))
                        T0[t, th, x, min(max(x + u, 0), X - 1)] = 1.0
                        continue
                    wts /= wts.sum()
                    for ui, u in enumerate((-1, 0, 1)):
                        if wts[ui] > 0:
                            T0[t, th, x, x + u] += wts[ui]
        self.T0 = T0
        self.ia = np.array([self.X, self.T, self.W, self.vbar, self.tr, self.xs[0], self.xs[1]], dtype=np.int64)
        self.fa = np.array([self.cr, self.gR, self.wR, self.eta, self.pmin, self.wB, self.cd, self.kM,
                            self.kA, self.lam, self.bmin, self.gB], dtype=np.float64)

    def violation_prob(self, psurv):
        # violation probability: at least Lstar fishing vessels reach the zone uninterdicted
        return 1.0 - binom.cdf(self.Lstar - 1, self.Na, psurv)


# ---------------------------------------------------------------------------------------------
# HMM observer models.  Each model: Tm[t,S,S], Om[k,r,S,X], thw[k,S,2], ep[S] (epistemic partition)
# ---------------------------------------------------------------------------------------------
class Model:
    def __init__(self, Tm, Om, thw, ep, nE, b0, kind, nm0=None):
        self.Tm, self.Om, self.thw, self.ep, self.nE, self.b0 = Tm, Om, thw, ep.astype(np.int64), nE, b0
        self.kind = kind
        self.S = b0.size
        self.nm0 = nm0 if nm0 is not None else self.S   # states 0..nm0-1 belong to M0 (meta models)


def model_R1(P):
    X, T = P.X, P.T
    S = 2 * X
    Tm = np.zeros((T + 1, S, S))
    for t in range(T + 1):
        for th in range(2):
            Tm[t, th * X:(th + 1) * X, th * X:(th + 1) * X] = P.T0[t, th]
    Om = np.zeros((T + 1, 2, S, X))
    thw = np.zeros((T + 1, S, 2))
    for th in range(2):
        for x in range(X):
            Om[:, :, th * X + x, :] = P.Zb[:, :, x, :]
            thw[:, th * X + x, th] = 1.0
    ep = np.repeat(np.arange(2), X)
    b0 = np.zeros(S)
    b0[P.x0] = 0.5
    b0[X + P.x0] = 0.5
    return Model(Tm, Om, thw, ep, 2, b0, 'R1')


def m1_tables(P, rhoth, varpi):
    """enlarged model M1: state (th,x,dt) index th*3X + x*3 + (dt+1)"""
    X, T = P.X, P.T
    S = 6 * X
    Tm = np.zeros((T + 1, S, S))
    pd = P.pdec
    for t in range(T + 1):
        for th in range(2):
            for x in range(X):
                for di in range(3):
                    s = th * 3 * X + x * 3 + di
                    for th2 in range(2):
                        ps = (1 - rhoth) if th2 == th else rhoth
                        for x2 in range(X):
                            px = P.T0[t, th2, x, x2]
                            if px == 0:
                                continue
                            for di2 in range(3):
                                pdd = (1 - varpi) * pd[di2] + (varpi if di2 == di else 0.0)
                                Tm[t, s, th2 * 3 * X + x2 * 3 + di2] += ps * px * pdd
    Om = np.zeros((T + 1, 2, S, X))
    thw = np.zeros((T + 1, S, 2))
    for th in range(2):
        for x in range(X):
            for di, dd in enumerate((-1, 0, 1)):
                s = th * 3 * X + x * 3 + di
                Om[:, 0, s, :] = P.Z[:, 0, min(max(x + dd, 0), X - 1), :]
                Om[:, 1, s, :] = P.Z[:, 1, x, :]
                thw[:, s, th] = 1.0
    return Tm, Om, thw


def lift_M0_to_M1(P, t, rhoth, th, x):
    """distribution over M1 states at t+1 after a switch from M0 state (th,x) at t"""
    X = P.X
    out = np.zeros(6 * X)
    for th2 in range(2):
        ps = (1 - rhoth) if th2 == th else rhoth
        for x2 in range(X):
            px = P.T0[t, th2, x, x2]
            if px == 0:
                continue
            for di2 in range(3):
                out[th2 * 3 * X + x2 * 3 + di2] += ps * px * P.pdec[di2]
    return out


def model_M1only(P, rhoth=None, varpi=None):
    rhoth = P.rhoth if rhoth is None else rhoth
    varpi = P.varpi if varpi is None else varpi
    Tm, Om, thw = m1_tables(P, rhoth, varpi)
    X = P.X
    ep = np.array([s // (3 * X) for s in range(6 * X)])
    b0 = np.zeros(6 * X)
    for th in range(2):
        for di in range(3):
            b0[th * 3 * X + P.x0 * 3 + di] = 0.5 * P.pdec[di]
    return Model(Tm, Om, thw, ep, 2, b0, 'M1')


def model_FE(P, rho=None, rhoth=None, varpi=None, base=None):
    """exact two-level model: joint HMM over {0}x(M0 states) U {1}x(M1 states)"""
    rho = P.rho if rho is None else rho
    rhoth = P.rhoth if rhoth is None else rhoth
    varpi = P.varpi if varpi is None else varpi
    base = model_R1(P) if base is None else base
    X, T = P.X, P.T
    S0 = base.S
    T1, O1, thw1 = m1_tables(P, rhoth, varpi)
    S1 = 6 * X
    S = S0 + S1
    Tm = np.zeros((T + 1, S, S))
    for t in range(T + 1):
        Tm[t, :S0, :S0] = (1 - rho) * base.Tm[t]
        for th in range(2):
            for x in range(X):
                Tm[t, th * X + x, S0:] = rho * lift_M0_to_M1(P, t, rhoth, th, x)
        Tm[t, S0:, S0:] = T1[t]
    Om = np.concatenate([base.Om, O1], axis=2)
    thw = np.concatenate([base.thw, thw1], axis=1)
    ep = np.concatenate([base.ep, 2 + np.array([s // (3 * X) for s in range(S1)])])
    b0 = np.concatenate([base.b0, np.zeros(S1)])
    m = Model(Tm, Om, thw, ep, 4, b0, 'FE', nm0=S0)
    m.rho, m.rhoth, m.varpi = rho, rhoth, varpi
    return m


def model_R0(P):
    X, T = P.X, P.T
    Tm = np.zeros((T + 1, X, X))
    for t in range(T + 1):
        for x in range(X):
            nb = [x + u for u in (-1, 0, 1) if 0 <= x + u < X]
            for xn in nb:
                Tm[t, x, xn] = 1.0 / len(nb)
    # P(nearest zone to x_T is th | x_t = x)
    thw = np.zeros((T + 1, X, 2))
    near = np.zeros((X, 2))
    for x in range(X):
        d0, d1 = abs(x - P.xs[0]), abs(x - P.xs[1])
        if d0 < d1:
            near[x, 0] = 1
        elif d1 < d0:
            near[x, 1] = 1
        else:
            near[x] = 0.5
    M = np.eye(X)
    thw[T] = near
    for t in range(T - 1, -1, -1):
        thw[t] = Tm[t] @ thw[t + 1]
    Om = np.zeros((T + 1, 2, X, X))
    Om[:] = P.Zb
    ep = np.arange(X)
    b0 = np.zeros(X)
    b0[P.x0] = 1.0
    return Model(Tm, Om, thw, ep, X, b0, 'R0')


# ---------------------------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------------------------
@njit(cache=True)
def kl(p, q):
    s = 0.0
    for i in range(p.size):
        if p[i] > 1e-300:
            s += p[i] * (np.log(p[i]) - np.log(max(q[i], 1e-300)))
    return s


@njit(cache=True)
def softmax_neg(G, g):
    m = np.inf
    for i in range(G.size):
        if G[i] < m:
            m = G[i]
    out = np.zeros(G.size)
    s = 0.0
    for i in range(G.size):
        if np.isfinite(G[i]):
            out[i] = np.exp(-g * (G[i] - m))
            s += out[i]
    return out / s


@njit(cache=True)
def obs_rollout(t0, w0, b0, b1, chi, wR, T, W, vbar):
    # min over allocation paths of sum_{j>t0} -wR*(b0*chi[j,w,0]+b1*chi[j,w,1])
    V = np.zeros(W + 1)
    for j in range(T, t0, -1):
        Vn = np.empty(W + 1)
        for w in range(W + 1):
            best = np.inf
            for v in range(-vbar, vbar + 1):
                wn = w + v
                if wn < 0 or wn > W:
                    continue
                c = -wR * (b0 * chi[j, wn, 0] + b1 * chi[j, wn, 1]) + V[wn]
                if c < best:
                    best = c
            Vn[w] = best
        V = Vn
    return V[w0]


@njit(cache=True)
def obs_path(t0, w0, b0, b1, chi, wR, T, W, vbar):
    # allocation path chosen by a observer with fixed belief (used by fleet's rollout)
    n = T - t0
    Vs = np.zeros((n + 1, W + 1))
    for k in range(n - 1, -1, -1):
        j = t0 + k + 1
        for w in range(W + 1):
            best = np.inf
            for v in range(-vbar, vbar + 1):
                wn = w + v
                if wn < 0 or wn > W:
                    continue
                c = -wR * (b0 * chi[j, wn, 0] + b1 * chi[j, wn, 1]) + Vs[k + 1, wn]
                if c < best:
                    best = c
            Vs[k, w] = best
    path = np.empty(n, dtype=np.int64)
    w = w0
    for k in range(n):
        j = t0 + k + 1
        best = np.inf
        bw = w
        for v in range(-vbar, vbar + 1):
            wn = w + v
            if wn < 0 or wn > W:
                continue
            c = -wR * (b0 * chi[j, wn, 0] + b1 * chi[j, wn, 1]) + Vs[k + 1, wn]
            if c < best - 1e-12:
                best = c
                bw = wn
        path[k] = bw
        w = bw
    return path


@njit(cache=True)
def predict(b, Tt):
    S = b.size
    out = np.zeros(S)
    for i in range(S):
        if b[i] > 1e-14:
            for j in range(S):
                out[j] += b[i] * Tt[i, j]
    return out


@njit(cache=False)
def obs_G(b, t, w, Kr, depth, H, Tm, Om, thw, ep, nE, chi, ia, fa, eta_on):
    """EFE of each observer action (10) at a node. Returns G array (inf = inadmissible)."""
    X, T, W, vbar, tr = ia[0], ia[1], ia[2], ia[3], ia[4]
    cr, wR, eta, pmin = fa[0], fa[2], fa[3] * eta_on, fa[4]
    S = b.size
    G = np.full(NA_O, np.inf)
    bp = predict(b, Tm[t])
    eprior = np.zeros(nE)
    for s in range(S):
        eprior[ep[s]] += bp[s]
    post = np.zeros(S)
    epost = np.zeros(nE)
    for r in range(2):
        if r == 1 and (t < tr or Kr < 1):
            continue
        acc = np.zeros(2 * vbar + 1)
        valid = np.zeros(2 * vbar + 1)
        for v in range(-vbar, vbar + 1):
            if 0 <= w + v <= W:
                valid[v + vbar] = 1
        ptot = 0.0
        for o in range(X):
            po = 0.0
            for s in range(S):
                po += bp[s] * Om[t + 1, r, s, o]
            if po < pmin:
                continue
            ptot += po
            b0 = 0.0
            b1 = 0.0
            for e in range(nE):
                epost[e] = 0.0
            for s in range(S):
                post[s] = bp[s] * Om[t + 1, r, s, o] / po
                b0 += post[s] * thw[t + 1, s, 0]
                b1 += post[s] * thw[t + 1, s, 1]
                epost[ep[s]] += post[s]
            epi = kl(epost, eprior) if eta > 0 else 0.0
            for v in range(-vbar, vbar + 1):
                if valid[v + vbar] == 0:
                    continue
                wn = w + v
                risk = -wR * (b0 * chi[t + 1, wn, 0] + b1 * chi[t + 1, wn, 1])
                if depth + 1 < H and t + 1 < T:
                    Gc = obs_G(post.copy(), t + 1, wn, Kr - r, depth + 1, H, Tm, Om, thw, ep, nE, chi, ia, fa, eta_on)
                    cv = np.inf
                    for a in range(NA_O):
                        if Gc[a] < cv:
                            cv = Gc[a]
                else:
                    cv = obs_rollout(t + 1, wn, b0, b1, chi, wR, T, W, vbar)
                acc[v + vbar] += po * (risk - eta * epi + cv)
        for v in range(-vbar, vbar + 1):
            if valid[v + vbar] == 1:
                G[(v + vbar) * 2 + r] = acc[v + vbar] / ptot + cr * r
    return G


@njit(cache=True)
def bayes(b, Tt, Om_kr, o):
    bp = predict(b, Tt)
    S = b.size
    post = np.zeros(S)
    z = 0.0
    for s in range(S):
        post[s] = bp[s] * Om_kr[s, o]
        z += post[s]
    return post / z, z, bp


@njit(cache=False)
def fleet_G(bR, t, x, w, Kd, Kr, depth, H, th, Tm, Om, thw, ep, nE, chi, ia, fa, Z, adm, btype,
           use_dec, HNr):
    """EFE of each fleet action (9). btype: 0 M-type, 1 A-type, 2 task only.
    Observer's simultaneous action predicted by nested observer planner of horizon HNr."""
    X, T, W, vbar = ia[0], ia[1], ia[2], ia[3]
    gR, pmin, wB, cd, kM, kA, lam, bmin = fa[1], fa[4], fa[5], fa[6], fa[7], fa[8], fa[9], fa[10]
    wR = fa[2]
    S = bR.size
    GB = np.full(NA_F, np.inf)
    GR = obs_G(bR, t, w, Kr, 0, HNr, Tm, Om, thw, ep, nE, chi, ia, fa, 1.0)
    piR = softmax_neg(GR, gR)
    tot = 0.0
    for a in range(NA_O):
        if piR[a] < 0.02:
            piR[a] = 0.0
        tot += piR[a]
    piR /= tot
    bp = predict(bR, Tm[t])
    acc = np.zeros(NA_F)
    okb = np.zeros(NA_F)
    for ui in range(3):
        if adm[t, th, x, ui] == 0:
            continue
        for di in range(3):
            if di != 1 and (use_dec == 0 or Kd < 1):
                continue
            okb[ui * 3 + di] = 1
    post = np.zeros(S)
    for ar in range(NA_O):
        if piR[ar] == 0.0:
            continue
        v = ar // 2 - vbar
        r = ar % 2
        wn = w + v
        pr = np.zeros(X)
        for o in range(X):
            for s in range(S):
                pr[o] += bp[s] * Om[t + 1, r, s, o]
        # observer posterior and fleet-side stage terms per o (independent of fleet action)
        prefo = np.zeros(X)
        b0o = np.zeros(X)
        b1o = np.zeros(X)
        posts = np.zeros((X, S))
        for o in range(X):
            if pr[o] < 1e-300:
                continue
            b0 = 0.0
            b1 = 0.0
            for s in range(S):
                posts[o, s] = bp[s] * Om[t + 1, r, s, o] / pr[o]
                b0 += posts[o, s] * thw[t + 1, s, 0]
                b1 += posts[o, s] * thw[t + 1, s, 1]
            b0o[o] = b0
            b1o[o] = b1
            if btype == 0:
                bt = b0 if th == 0 else b1
                prefo[o] = kM * np.log(max(bt, bmin))
            elif btype == 1:
                prefo[o] = -kA * (np.log(max(b0, bmin)) + np.log(max(b1, bmin)))
        stage_task = wB * chi[t + 1, wn, th]
        for ab in range(NA_F):
            if okb[ab] == 0:
                continue
            u = ab // 3 - 1
            d = ab % 3 - 1
            xn = x + u
            xa = xn + (1 - r) * d
            if xa < 0:
                xa = 0
            if xa > X - 1:
                xa = X - 1
            q = Z[t + 1, r, xa]
            D = kl(q, pr)
            val = 0.0
            qt = 0.0
            for o in range(X):
                if q[o] < pmin:
                    continue
                qt += q[o]
                st = stage_task + prefo[o]
                if depth + 1 < H and t + 1 < T:
                    Gc = fleet_G(posts[o].copy(), t + 1, xn, wn, Kd - abs(d), Kr - r, depth + 1, H, th, Tm, Om, thw,
                                ep, nE, chi, ia, fa, Z, adm, btype, use_dec, HNr)
                    cv = np.inf
                    for a2 in range(NA_F):
                        if Gc[a2] < cv:
                            cv = Gc[a2]
                else:
                    path = obs_path(t + 1, wn, b0o[o], b1o[o], chi, wR, T, W, vbar)
                    cv = 0.0
                    for k in range(path.size):
                        cv += wB * chi[t + 2 + k, path[k], th]
                val += q[o] * (st + cv)
            acc[ab] += piR[ar] * (val / qt + cd * abs(d) + lam * D)
    for ab in range(NA_F):
        if okb[ab] == 1:
            GB[ab] = acc[ab]
    return GB


@njit(cache=False)
def obs_loglik_action(bR, t, w, Kr, ar, Tm, Om, thw, ep, nE, chi, ia, fa, HNr):
    GR = obs_G(bR, t, w, Kr, 0, HNr, Tm, Om, thw, ep, nE, chi, ia, fa, 1.0)
    pi = softmax_neg(GR, fa[1])
    return max(pi[ar], 1e-12)
