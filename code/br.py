"""Trained adversary: tabular Q-learning fleet trained against a frozen observer."""
import numpy as np
from agents import obs_dec, NA_F


def admissible(P, t, th, x, Kd):
    ok = np.zeros(NA_F, dtype=bool)
    for a in range(NA_F):
        u, d = a // 3 - 1, a % 3 - 1
        ok[a] = P.adm[t, th, x, u + 1] == 1 and not (d != 0 and Kd < 1)
    return ok


def train_br(P, obs, episodes, seed, QB0=None):
    sh = (P.T + 1, P.X, 2, P.W + 1, P.Kd0 + 1, P.Kr0 + 1, NA_F)
    Q = np.zeros(sh)
    if QB0 is not None:
        Q[:] = QB0[:, :, :, :, :, None, :]
    rng = np.random.default_rng(seed)
    curve = []
    for e in range(episodes):
        frac = e / episodes
        eps = 0.2 + (0.01 - 0.2) * frac
        alpha = 0.2 + (0.02 - 0.2) * frac
        th = e % 2
        obs.reset(rng)
        x, w, Kd, Kr = P.x0, P.W // 2, P.Kd0, P.Kr0
        ls = 0.0
        for t in range(P.T):
            ok = admissible(P, t, th, x, Kd)
            q = Q[t, x, th, w, Kd, Kr]
            if rng.random() < eps:
                ab = int(rng.choice(np.flatnonzero(ok)))
            else:
                qq = np.where(ok, q, -np.inf)
                ab = int(rng.choice(np.flatnonzero(qq == qq.max())))
            ar = obs.act(t, w, Kr)
            u, d = ab // 3 - 1, ab % 3 - 1
            v, r = obs_dec(ar, P)
            xn = min(max(x + u, 0), P.X - 1)
            wn = min(max(w + v, 0), P.W)
            xa = min(max(xn + (1 - r) * d, 0), P.X - 1)
            o = int(rng.choice(P.X, p=P.Z[t + 1, r, xa]))
            obs.observe(t, ar, o)
            Kdn, Krn = Kd - (d != 0), Kr - r
            rew = -P.chi[t + 1, wn, th] - P.cd * abs(d)
            ls += P.chi[t + 1, wn, th]
            if t + 1 < P.T:
                ok2 = admissible(P, t + 1, th, xn, Kdn)
                nxt = Q[t + 1, xn, th, wn, Kdn, Krn][ok2].max()
            else:
                nxt = 0.0
            Q[t, x, th, w, Kd, Kr, ab] += alpha * (rew + nxt - Q[t, x, th, w, Kd, Kr, ab])
            x, w, Kd, Kr = xn, wn, Kdn, Krn
        curve.append(1 - np.exp(-ls))
    return Q, np.array(curve)


class FleetBR:
    name = 'BR'
    uses_budget = True

    def __init__(self, P, Q):
        self.P, self.Q = P, Q

    def reset(self, rng, th):
        self.rng, self.th = rng, th

    def act(self, t, x, w, Kd, Kr):
        ok = admissible(self.P, t, self.th, x, Kd)
        q = np.where(ok, self.Q[t, x, self.th, w, Kd, Kr], -np.inf)
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def observe(self, t, ab, ar, xn, d, r):
        pass
