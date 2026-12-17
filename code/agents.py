import numpy as np
from numba import njit
import eng
from eng import (Params, model_R1, model_FE, model_M1only, model_R0, m1_tables, lift_M0_to_M1,
                 obs_G, fleet_G, bayes, softmax_neg, obs_loglik_action, predict, NA_O, NA_F)


def obs_dec(ar, P):
    return ar // 2 - P.vbar, ar % 2


def obs_idx(v, r, P):
    return (v + P.vbar) * 2 + r


def entropy(p):
    p = p[p > 1e-300]
    return float(-(p * np.log(p)).sum())


# =============================================================================================
# observer agents
# =============================================================================================
class ObserverAIF:
    """generic active-inference observer agent on an HMM model (R0, R1, I-POMDP, M1-only, R1-FE)."""
    name = 'R1'

    def __init__(self, P, model, H=None, eta_on=1.0, name=None, ood=None):
        self.P, self.m, self.H, self.eta_on = P, model, (P.HR if H is None else H), eta_on
        if name:
            self.name = name
        self.ood = ood   # None | 'meta' (hard switch on mu>=0.5)

    def reset(self, rng):
        self.rng = rng
        self.b = self.m.b0.copy()
        self.mu = [0.0]
        self.llr = [0.0]       # ln Lambda_t (meta models)
        self.surpr = []        # -ln p(o_t)
        self.ent = []          # entropy of predictive
        self.triggered = False
        self.det = None
        self.sorties = []
        self.bth = [self.marg(0)]

    def marg(self, k):
        return self.b @ self.m.thw[k]

    def ood_action(self, t, w, Kr):
        P = self.P
        tgt = P.W // 2
        v = int(np.clip(tgt - w, -P.vbar, P.vbar))
        r = 1 if (t >= P.tr and Kr >= 1) else 0
        return obs_idx(v, r, P)

    def act(self, t, w, Kr):
        P = self.P
        if self.triggered:
            return self.ood_action(t, w, Kr)
        m = self.m
        b = self.b
        if self.ood == 'meta':      # plan with the in-family part only
            b = self.b[:m.nm0].copy()
            b /= b.sum()
            G = obs_G(b, t, w, Kr, 0, self.H, self.base.Tm, self.base.Om, self.base.thw, self.base.ep,
                      self.base.nE, P.chi, P.ia, P.fa, self.eta_on)
        else:
            G = obs_G(b, t, w, Kr, 0, self.H, m.Tm, m.Om, m.thw, m.ep, m.nE, P.chi, P.ia, P.fa, self.eta_on)
        pi = softmax_neg(G, P.gR)
        return int(self.rng.choice(NA_O, p=pi))

    def observe(self, t, ar, o):
        P, m = self.P, self.m
        v, r = obs_dec(ar, P)
        self.sorties.append(r)
        bp = predict(self.b, m.Tm[t])
        po = m.Om[t + 1, r][:, o]
        pred = bp @ m.Om[t + 1, r]
        self.surpr.append(-np.log(pred[o]))
        self.ent.append(entropy(pred))
        if m.kind == 'FE':
            n0 = m.nm0
            m0, m1 = bp[:n0].sum(), bp[n0:].sum()
            p0 = (bp[:n0] @ po[:n0]) / m0
            p1 = (bp[n0:] @ po[n0:]) / m1
            self.llr.append(np.log(p1) - np.log(p0))
        post = bp * po
        self.b = post / post.sum()
        if m.kind == 'FE':
            self.mu.append(float(self.b[m.nm0:].sum()))
            if self.ood == 'meta' and self.mu[-1] >= 0.5 and not self.triggered:
                self.triggered = True
                self.det = t + 1
        self.bth.append(self.marg(t + 1))


class ObserverAleph(ObserverAIF):
    name = 'aleph'

    def __init__(self, P, delta=0.45, H=None):
        super().__init__(P, model_R1(P), H=H)
        self.delta = delta

    def observe(self, t, ar, o):
        super().observe(t, ar, o)
        if not self.triggered and t + 1 >= 3:
            s, h = sum(self.surpr), sum(self.ent)
            if abs(s - h) > self.delta * h:
                self.triggered = True
                self.det = t + 1


class ObserverRule:
    """rule-based observers on top of an in-family O1 filter: SPRT, even split, late commit"""

    def __init__(self, P, kind, par=None):
        self.P, self.kind, self.par = P, kind, par
        self.m = model_R1(P)
        self.name = kind

    def reset(self, rng):
        self.rng = rng
        self.b = self.m.b0.copy()
        self.committed = None
        self.det = None
        self.sorties = []
        self.bth = [self.b @ self.m.thw[0]]

    def act(self, t, w, Kr):
        P = self.P
        bt = self.b @ self.m.thw[t]
        if self.kind == 'hedge':
            tgt, r = P.W // 2, 0
        elif self.kind == 'sprt':
            A = np.log((1 - self.par) / self.par)
            llr = np.log(max(bt[0], 1e-300)) - np.log(max(bt[1], 1e-300))
            if abs(llr) >= A:
                self.committed = 0 if llr > 0 else 1
            tgt = P.W // 2 if self.committed is None else (P.W if self.committed == 0 else 0)
            r = 0
        elif self.kind == 'late':
            tc = self.par
            if t < tc:
                tgt = P.W // 2
            else:
                tgt = P.W if bt[0] >= bt[1] else 0
            r = 1 if (t in (tc - 2, tc - 1) and t >= P.tr and Kr >= 1) else 0
        v = int(np.clip(tgt - w, -P.vbar, P.vbar))
        return obs_idx(v, r, P)

    def observe(self, t, ar, o):
        v, r = obs_dec(ar, self.P)
        self.sorties.append(r)
        self.b, _, _ = bayes(self.b, self.m.Tm[t], self.m.Om[t + 1, r], o)
        self.bth.append(self.b @ self.m.thw[t + 1])


class ObserverMARL:
    name = 'MARL'

    def __init__(self, P, QR):
        self.P, self.QR = P, QR

    def reset(self, rng):
        self.rng = rng
        self.o, self.op = self.P.x0, self.P.x0
        self.det = None
        self.sorties = []

    def act(self, t, w, Kr):
        P = self.P
        sg = int(np.sign(self.o - self.op)) + 1
        q = self.QR[t, w, self.o, sg, Kr].copy()
        for a in range(NA_O):
            v, r = obs_dec(a, P)
            if not (0 <= w + v <= P.W) or (r == 1 and (t < P.tr or Kr < 1)):
                q[a] = -np.inf
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def observe(self, t, ar, o):
        self.sorties.append(ar % 2)
        self.op, self.o = self.o, o


# ------------------------------------------------------------------------------------------------
# R2 (models fleet as B1) and R2-FE
# ------------------------------------------------------------------------------------------------
class ObserverR2(ObserverAIF):
    name = 'R2'

    def __init__(self, P, fe=False, rho=None, rhoth=None, varpi=None, H=None, eta_on=1.0, pi0=0.0):
        self.P, self.H, self.eta_on = P, (P.HR if H is None else H), eta_on
        self.fe = fe
        self.pi0 = pi0
        self.rho = P.rho if rho is None else rho
        self.rhoth = P.rhoth if rhoth is None else rhoth
        self.varpi = P.varpi if varpi is None else varpi
        self.ood = None
        X, K = P.X, P.Kd0 + 1
        self.K = K
        self.S0 = 2 * X * K * 3
        self.r0 = model_R0(P)
        T = P.T
        S0 = self.S0
        Om = np.zeros((T + 1, 2, S0, X))
        thw = np.zeros((T + 1, S0, 2))
        for th in range(2):
            for x in range(X):
                for kd in range(K):
                    for di, dd in enumerate((-1, 0, 1)):
                        s = self.idx(th, x, kd, di)
                        Om[:, 0, s] = P.Z[:, 0, min(max(x + dd, 0), X - 1)]
                        Om[:, 1, s] = P.Z[:, 1, x]
                        thw[:, s, th] = 1
        ep = np.array([s // (X * K * 3) for s in range(S0)])
        if fe:
            T1, O1, thw1 = m1_tables(P, self.rhoth, self.varpi)
            self.T1 = T1
            Om = np.concatenate([Om, O1], axis=2)
            thw = np.concatenate([thw, thw1], axis=1)
            ep = np.concatenate([ep, 2 + np.array([s // (3 * X) for s in range(6 * X)])])
            self.lift = np.zeros((T + 1, 2, X, 6 * X))
            for t in range(T + 1):
                for th in range(2):
                    for x in range(X):
                        self.lift[t, th, x] = lift_M0_to_M1(P, t, self.rhoth, th, x)
        self.Om, self.thw, self.ep = Om, thw, ep.astype(np.int64)
        self.nE = 4 if fe else 2
        self.S = Om.shape[2]
        self.nm0 = S0

    def idx(self, th, x, kd, di):
        return ((th * self.P.X + x) * self.K + kd) * 3 + di

    def reset(self, rng):
        self.rng = rng
        P = self.P
        b = np.zeros(self.S)
        for th in range(2):
            b[self.idx(th, P.x0, P.Kd0, 1)] = 0.5 * (1 - self.pi0)
            if self.fe and self.pi0 > 0:
                b[self.S0 + th * 3 * P.X + P.x0 * 3 + 1] = 0.5 * self.pi0
        self.b = b
        self.b0r = self.r0.b0.copy()
        self.mu = [float(self.pi0)]
        self.llr = [0.0]
        self.surpr, self.ent = [], []
        self.triggered, self.det = False, None
        self.sorties = []
        self.bth = [np.array([0.5, 0.5])]
        self.cur_w, self.cur_Kr = P.W // 2, P.Kr0
        self.Tt = None

    def build_T(self, t, w, Kr):
        P, X, K, S0 = self.P, self.P.X, self.K, self.S0
        Tt = np.zeros((self.S, self.S))
        mass = self.b[:S0].reshape(2, X, K, 3).sum(axis=3)
        r0 = self.r0
        for th in range(2):
            for x in range(X):
                for kd in range(K):
                    rows = [self.idx(th, x, kd, di) for di in range(3)]
                    if mass[th, x, kd] > 1e-9:
                        GB = fleet_G(self.b0r, t, x, w, kd, Kr, 0, P.HN, th, r0.Tm, r0.Om, r0.thw, r0.ep, r0.nE,
                                    P.chi, P.ia, P.fa, P.Z, P.adm, 0, 1, 1)
                        pi = softmax_neg(GB, P.gB)
                    else:
                        pi = np.zeros(NA_F)
                        for ui in range(3):
                            if P.adm[t, th, x, ui]:
                                pi[ui * 3 + 1] = 1.0
                        if pi.sum() == 0:
                            u = int(np.sign(P.xs[th] - x))
                            pi[(u + 1) * 3 + 1] = 1.0
                        pi /= pi.sum()
                    for ab in range(NA_F):
                        if pi[ab] <= 0:
                            continue
                        u, d = ab // 3 - 1, ab % 3 - 1
                        xn = min(max(x + u, 0), X - 1)
                        kn = max(kd - abs(d), 0)
                        s2 = self.idx(th, xn, kn, d + 1)
                        for s in rows:
                            Tt[s, s2] += pi[ab]
        if self.fe:
            rho = self.rho
            Tt[:S0, :S0] *= (1 - rho)
            for th in range(2):
                for x in range(X):
                    for kd in range(K):
                        for di in range(3):
                            Tt[self.idx(th, x, kd, di), S0:] = rho * self.lift[t, th, x]
            Tt[S0:, S0:] = self.T1[t]
        return Tt

    def act(self, t, w, Kr):
        P = self.P
        Tt = self.build_T(t, w, Kr)
        self.Tt = Tt
        Tm = np.empty((P.T + 1, self.S, self.S))
        Tm[:] = Tt
        G = obs_G(self.b, t, w, Kr, 0, self.H, Tm, self.Om, self.thw, self.ep, self.nE, P.chi, P.ia, P.fa,
                  self.eta_on)
        pi = softmax_neg(G, P.gR)
        return int(self.rng.choice(NA_O, p=pi))

    def observe(self, t, ar, o):
        P = self.P
        v, r = obs_dec(ar, P)
        self.sorties.append(r)
        bp = predict(self.b, self.Tt)
        po = self.Om[t + 1, r][:, o]
        pred = bp @ self.Om[t + 1, r]
        self.surpr.append(-np.log(pred[o]))
        self.ent.append(entropy(pred))
        if self.fe:
            n0 = self.nm0
            p0 = (bp[:n0] @ po[:n0]) / bp[:n0].sum()
            p1 = (bp[n0:] @ po[n0:]) / bp[n0:].sum()
            self.llr.append(np.log(p1) - np.log(p0))
        post = bp * po
        self.b = post / post.sum()
        if self.fe:
            self.mu.append(float(self.b[self.nm0:].sum()))
        self.bth.append(self.b @ self.thw[t + 1])
        r0 = self.r0
        self.b0r, _, _ = bayes(self.b0r, r0.Tm[t], r0.Om[t + 1, r], o)


# =============================================================================================
# fleet agents
# =============================================================================================
class FleetHonest:
    name = 'B0'
    uses_budget = False

    def __init__(self, P):
        self.P = P

    def reset(self, rng, th):
        self.rng, self.th = rng, th

    def act(self, t, x, w, Kd, Kr):
        P = self.P
        p = P.T0[t, self.th, x]
        xn = int(self.rng.choice(P.X, p=p))
        u = xn - x
        d = int(self.rng.choice(3, p=P.pdec)) - 1
        return (u + 1) * 3 + (d + 1)

    def observe(self, t, ab, ar, xn, d, r):
        pass


class FleetDPP(FleetHonest):
    name = 'DPP'

    def act(self, t, x, w, Kd, Kr):
        P = self.P
        th = self.th
        cov = P.xs[1 - th]
        u_c = int(np.sign(cov - x))
        if P.adm[t, th, x, u_c + 1]:
            u = u_c
        elif P.adm[t, th, x, 1] and abs(x - P.xs[th]) <= 1:
            u = 0
        else:
            u = int(np.sign(P.xs[th] - x))
            if not P.adm[t, th, x, u + 1]:
                cands = [uu for uu in (-1, 0, 1) if P.adm[t, th, x, uu + 1]]
                u = cands[0] if cands else 0
        return (u + 1) * 3 + 1


class FleetAIF:
    """B1 (nested R0), B2 (nested R1), B2-A, B2-MA (nested R1-FE)"""
    uses_budget = True

    def __init__(self, P, nested, btype=0, name='B2', H=None, use_dec=1, Np=None):
        self.P, self.nm, self.btype, self.name = P, nested, btype, name
        self.H = P.HB if H is None else H
        self.use_dec = use_dec
        self.Np = P.Np if Np is None else Np

    def reset(self, rng, th):
        self.rng, self.th = rng, th
        self.parts = np.tile(self.nm.b0, (self.Np, 1))
        self.wts = np.ones(self.Np) / self.Np
        self.last_w, self.last_Kr = None, None

    def act(self, t, x, w, Kd, Kr):
        P, m = self.P, self.nm
        self.last_w, self.last_Kr = w, Kr
        bbar = self.wts @ self.parts
        G = fleet_G(bbar, t, x, w, Kd, Kr, 0, self.H, self.th, m.Tm, m.Om, m.thw, m.ep, m.nE, P.chi, P.ia, P.fa,
                   P.Z, P.adm, self.btype, self.use_dec, P.HN)
        best = np.flatnonzero(G <= G.min() + 1e-12)
        return int(self.rng.choice(best))

    def observe(self, t, ab, ar, xn, d, r):
        P, m = self.P, self.nm
        w, Kr = self.last_w, self.last_Kr
        lik = np.array([obs_loglik_action(self.parts[i], t, w, Kr, ar, m.Tm, m.Om, m.thw, m.ep, m.nE, P.chi,
                                          P.ia, P.fa, P.HN) for i in range(self.Np)])
        self.wts = self.wts * lik
        self.wts /= self.wts.sum()
        xa = min(max(xn + (1 - r) * d, 0), P.X - 1)
        q = P.Z[t + 1, r, xa]
        for i in range(self.Np):
            o = int(self.rng.choice(P.X, p=q))
            self.parts[i], _, _ = bayes(self.parts[i], m.Tm[t], m.Om[t + 1, r], o)
        ess = 1.0 / (self.wts ** 2).sum()
        if ess < self.Np / 2:
            idx = self.rng.choice(self.Np, size=self.Np, p=self.wts)
            self.parts = self.parts[idx].copy()
            self.wts = np.ones(self.Np) / self.Np


class FleetMARL:
    name = 'MARL-B'
    uses_budget = True

    def __init__(self, P, QB):
        self.P, self.QB = P, QB

    def reset(self, rng, th):
        self.rng, self.th = rng, th

    def act(self, t, x, w, Kd, Kr):
        P = self.P
        q = self.QB[t, x, self.th, w, min(Kd, self.QB.shape[4] - 1)].copy()   # budgets beyond training are capped
        for a in range(NA_F):
            u, d = a // 3 - 1, a % 3 - 1
            if not P.adm[t, self.th, x, u + 1] or (d != 0 and Kd < 1):
                q[a] = -np.inf
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def observe(self, t, ab, ar, xn, d, r):
        pass


class FleetCover(FleetHonest):
    """open-loop cover course from a parametrised family (adaptive worst-case evaluation)"""
    uses_budget = True

    def __init__(self, P, delay=0, depth=1.0, dec_feint=0, dec_reveal=0, dec_late=0):
        self.P = P
        self.delay, self.depth = delay, depth
        self.dec = (dec_feint, dec_reveal, dec_late)
        self.name = f'F{delay}{depth}{dec_feint}{dec_reveal}{dec_late}'

    def act(self, t, x, w, Kd, Kr):
        P, th = self.P, self.th
        cov = P.xs[1 - th]
        away = int(np.sign(cov - x))
        lim = P.x0 + int(round(self.depth * (cov - P.x0)))
        # cover course phase: move towards the cover story while the target stays reachable 'delay' epochs early
        feas_late = all(P.adm[t, th, x, away + 1] for _ in [0])
        tt = min(t + self.delay, P.T - 1)
        can_go = P.adm[tt, th, x, away + 1] if away != 0 else False
        if can_go and (x != lim):
            u, phase = away, 0
        elif P.adm[tt, th, x, 1] and abs(x - P.xs[th]) > 1:
            u, phase = 0, 0
        else:
            u = int(np.sign(P.xs[th] - x))
            phase = 1
            if not P.adm[t, th, x, u + 1]:
                cands = [uu for uu in (-1, 0, 1) if P.adm[t, th, x, uu + 1]]
                u = cands[0] if cands else 0
        if not P.adm[t, th, x, u + 1]:
            cands = [uu for uu in (-1, 0, 1) if P.adm[t, th, x, uu + 1]]
            u = int(np.sign(P.xs[th] - x)) if not cands else min(cands, key=lambda uu: abs(x + uu - P.xs[th]))
        d = 0
        late = t >= P.T - 3
        want = (self.dec[0] and phase == 0 and not late) or (self.dec[1] and phase == 1 and not late) or \
               (self.dec[2] and late)
        if want and Kd >= 1:
            d = away if away != 0 else int(np.sign(cov - P.xs[th]))
        return (u + 1) * 3 + (d + 1)


# =============================================================================================
# episode loop
# =============================================================================================
def cutover(P, xs, th):
    """observation index of the first move of the final approach to the true target (None if none)"""
    tgt = P.xs[th]
    last = -1
    for s in range(P.T):
        if abs(xs[s] - tgt) > 1 and abs(xs[s + 1] - tgt) >= abs(xs[s] - tgt):
            last = s
    return last + 2


def run_episode(P, obs, fleet, th, rng, keep=False, Pw=None):
    Pw = P if Pw is None else Pw
    obs.reset(rng)
    fleet.reset(rng, th)
    x, w, Kd, Kr = P.x0, P.W // 2, Pw.Kd0, P.Kr0
    xs, ws, os_, ds, us, rs, qs = [x], [w], [P.x0], [], [], [], []
    for t in range(P.T):
        ab = fleet.act(t, x, w, Kd, Kr)
        ar = obs.act(t, w, Kr)
        u, d = ab // 3 - 1, ab % 3 - 1
        v, r = obs_dec(ar, P)
        xn = min(max(x + u, 0), P.X - 1)
        wn = min(max(w + v, 0), P.W)
        xa = min(max(xn + (1 - r) * d, 0), P.X - 1)
        q = Pw.Z[t + 1, r, xa]
        o = int(rng.choice(P.X, p=q))
        obs.observe(t, ar, o)
        fleet.observe(t, ab, ar, xn, d, r)
        if fleet.uses_budget and d != 0:
            Kd -= 1
        Kr -= r
        x, w = xn, wn
        xs.append(x); ws.append(w); os_.append(o); ds.append(d); us.append(u); rs.append(r)
        if keep:
            qs.append(q)
    ls = sum(P.chi[j, ws[j], th] for j in range(P.T + 1))
    ps = float(np.exp(-ls))
    nu = cutover(P, xs, th)
    # pk: probability of zone violation
    res = dict(th=th, ir=1 - ps, ps=ps, pk=float(P.violation_prob(ps)), ws=np.array(ws), xs=np.array(xs),
               os=np.array(os_), ds=np.array(ds), rs=np.array(rs), nu=nu, det=getattr(obs, 'det', None),
               cover=float(np.mean([(ws[j] / P.W if th == 0 else 1 - ws[j] / P.W) for j in range(P.T + 1)
                                    if P.win[j]])))
    if hasattr(obs, 'mu'):
        res['mu'] = np.array(obs.mu)
    if hasattr(obs, 'llr'):
        res['llr'] = np.array(obs.llr)
    if hasattr(obs, 'bth'):
        res['bth'] = np.array([b[th] for b in obs.bth])
    if hasattr(obs, 'surpr'):
        res['surpr'] = np.array(obs.surpr)
        res['ent'] = np.array(obs.ent)
    if keep:
        res['qs'] = np.array(qs)
    return res


# ------------------------------------------------------------------------------------------------
# commitment check: hedge while the intent belief is below the break-even belief of the interdiction model
# ------------------------------------------------------------------------------------------------
def ir_window(P, c, t):
    """interdiction probability of one fishing vessel if coverage c is held over the remaining window j>t"""
    s = 1.0
    for j in range(t + 1, P.T + 1):
        if P.win[j]:
            s *= 1.0 - (P.phi0 + (P.phib[j] - P.phi0) * c)
    return 1.0 - s


def breakeven(P, t):
    lo, mid, hi = ir_window(P, 0.0, t), ir_window(P, 0.5, t), ir_window(P, 1.0, t)
    return (mid - lo) / (hi - lo) if hi > lo else 0.5


class HedgeCheck:
    """wraps a belief-based observer agent; mode 'H': balanced allocation while max_theta b < b*_t,
    mode 'S': flight reserve for T-3 and T-2, mode 'C': both, mode 'E': allocation level maximising expected
    interdiction over the remaining window, mode 'EC': 'E' with the flight reserve."""

    def __init__(self, obs, P, mode='H'):
        self.obs, self.P, self.mode = obs, P, mode
        self.name = obs.name + '-' + mode
        self.bstar = np.array([breakeven(P, t) for t in range(P.T + 1)])
        self.nover = 0

    def __getattr__(self, k):
        return getattr(self.obs, k)

    def reset(self, rng):
        self.obs.reset(rng)
        self.nover = 0

    def act(self, t, w, Kr):
        P = self.P
        a = self.obs.act(t, w, Kr)
        v, r = obs_dec(a, P)
        b = np.asarray(self.obs.bth[-1], dtype=float)
        b = b / b.sum()
        v0, r0 = v, r
        if self.mode in ('S', 'C', 'EC'):
            # flight reserve: two inspection flights for the epochs T-3 and T-2
            if t < P.T - 3:
                r = r if Kr > 2 else 0
            elif t in (P.T - 3, P.T - 2):
                r = 1 if (t >= P.tr and Kr >= 1) else 0
        if self.mode in ('H', 'C'):
            # hedge while the intent belief is below the break-even belief of the interdiction model
            if b.max() < self.bstar[t]:
                v = int(np.clip(P.W // 2 - w, -P.vbar, P.vbar))
        if self.mode in ('E', 'EC'):
            # control: reassignment that maximises the expected interdiction probability over the remaining
            # window under the planning belief (concave objective, any allocation level)
            best, bv = v, -1.0
            for vv in sorted(range(-P.vbar, P.vbar + 1), key=abs):
                wn = w + vv
                if wn < 0 or wn > P.W:
                    continue
                c0 = wn / P.W
                val = b[0] * ir_window(P, c0, t) + b[1] * ir_window(P, 1.0 - c0, t)
                if val > bv + 1e-12:
                    best, bv = vv, val
            v = best
        if (v, r) != (v0, r0):
            self.nover += 1
        return obs_idx(v, r, P)

    def observe(self, t, ar, o):
        self.obs.observe(t, ar, o)


# ------------------------------------------------------------------------------------------------
# alarm gate: after a certified audit alarm, commit only where the planning and audit beliefs agree
# ------------------------------------------------------------------------------------------------
class AlarmGate:
    """wraps an observer. A separate audit filter (two-level model on the level-1 honest model, hazard rho_a)
    raises the certified alarm R_t >= R_alpha. After the alarm, the observer holds the balanced assignment
    while its planning belief and the audit belief disagree on the most likely zone, and in the last decision
    epoch it commits to the zone that the audit belief favours. Flights are left to the wrapped observer."""

    def __init__(self, obs, P, rho_a, rhoth, alpha=0.1, always=False):
        from eng import model_FE
        self.obs, self.P, self.always = obs, P, always
        self.fe = model_FE(P, rho=rho_a, rhoth=rhoth)
        Ra = ((1 - rho_a) ** (-P.T) - 1) / alpha
        self.thr = Ra / (1 + Ra)
        self.name = obs.name + '-G'

    def __getattr__(self, k):
        return getattr(self.obs, k)

    def reset(self, rng):
        self.obs.reset(rng)
        self.bj = self.fe.b0.copy()
        self.alarm, self.t_alarm, self.ngate = False, None, 0
        self.baud = np.array([0.5, 0.5])

    def act(self, t, w, Kr):
        P = self.P
        a = self.obs.act(t, w, Kr)
        if not (self.alarm or self.always):
            return a
        v, r = obs_dec(a, P)
        b = np.asarray(self.obs.bth[-1], dtype=float)
        b = b / b.sum()
        if int(np.argmax(b)) != int(np.argmax(self.baud)):
            tgt = (P.W if self.baud[0] >= self.baud[1] else 0) if t >= P.T - 1 else P.W // 2
            v2 = int(np.clip(tgt - w, -P.vbar, P.vbar))
            if v2 != v:
                self.ngate += 1
            v = v2
        return obs_idx(v, r, P)

    def observe(self, t, ar, o):
        self.obs.observe(t, ar, o)
        v, r = obs_dec(ar, self.P)
        fe = self.fe
        bp = predict(self.bj, fe.Tm[t])
        bj = bp * fe.Om[t + 1, r][:, o]
        self.bj = bj / bj.sum()
        self.baud = self.bj @ fe.thw[t + 1]
        if (not self.alarm) and self.bj[fe.nm0:].sum() >= self.thr:
            self.alarm, self.t_alarm = True, t
