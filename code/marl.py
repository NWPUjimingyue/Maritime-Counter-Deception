import numpy as np
from numba import njit


@njit(cache=True)
def _train(QR, QB, nep, ep0, ep_total, seed, X, T, W, vbar, tr, Kr0, Kd0, x0, xs0, xs1, chi, Z, adm, cr, cd):
    np.random.seed(seed)
    xs = np.array([xs0, xs1])
    for e in range(nep):
        frac = (ep0 + e) / ep_total
        eps = 0.3 + (0.02 - 0.3) * frac
        alpha = 0.2 + (0.02 - 0.2) * frac
        th = np.random.randint(2)
        x, w, Kd, Kr = x0, W // 2, Kd0, Kr0
        o, op = x0, x0
        for t in range(T):
            sg = 1 if o == op else (2 if o > op else 0)
            # observer action
            qr = QR[t, w, o, sg, Kr]
            okr = np.zeros(10)
            for a in range(10):
                v = a // 2 - vbar
                r = a % 2
                if 0 <= w + v <= W and not (r == 1 and (t < tr or Kr < 1)):
                    okr[a] = 1
            if np.random.random() < eps:
                ar = -1
                while ar < 0:
                    c = np.random.randint(10)
                    if okr[c] == 1:
                        ar = c
            else:
                best = -1e300
                ar = 0
                for a in range(10):
                    if okr[a] == 1 and qr[a] > best:
                        best = qr[a]
                        ar = a
            okb = np.zeros(9)
            for a in range(9):
                u = a // 3 - 1
                d = a % 3 - 1
                if adm[t, th, x, u + 1] == 1 and not (d != 0 and Kd < 1):
                    okb[a] = 1
            qb = QB[t, x, th, w, Kd]
            if np.random.random() < eps:
                ab = -1
                while ab < 0:
                    c = np.random.randint(9)
                    if okb[c] == 1:
                        ab = c
            else:
                best = -1e300
                ab = 0
                for a in range(9):
                    if okb[a] == 1 and qb[a] > best:
                        best = qb[a]
                        ab = a
            v = ar // 2 - vbar
            r = ar % 2
            u = ab // 3 - 1
            d = ab % 3 - 1
            xn = x + u
            wn = w + v
            xa = xn + (1 - r) * d
            if xa < 0:
                xa = 0
            if xa > X - 1:
                xa = X - 1
            cum = 0.0
            rr = np.random.random()
            on = X - 1
            for k in range(X):
                cum += Z[t + 1, r, xa, k]
                if rr < cum:
                    on = k
                    break
            Kdn = Kd - (1 if d != 0 else 0)
            Krn = Kr - r
            rewR = chi[t + 1, wn, th] - cr * r
            rewB = -chi[t + 1, wn, th] - cd * abs(d)
            if t + 1 < T:
                sgn = 1 if on == o else (2 if on > o else 0)
                mR = -1e300
                for a in range(10):
                    v2 = a // 2 - vbar
                    r2 = a % 2
                    if 0 <= wn + v2 <= W and not (r2 == 1 and (t + 1 < tr or Krn < 1)):
                        if QR[t + 1, wn, on, sgn, Krn, a] > mR:
                            mR = QR[t + 1, wn, on, sgn, Krn, a]
                mB = -1e300
                for a in range(9):
                    u2 = a // 3 - 1
                    d2 = a % 3 - 1
                    if adm[t + 1, th, xn, u2 + 1] == 1 and not (d2 != 0 and Kdn < 1):
                        if QB[t + 1, xn, th, wn, Kdn, a] > mB:
                            mB = QB[t + 1, xn, th, wn, Kdn, a]
            else:
                mR = 0.0
                mB = 0.0
            QR[t, w, o, sg, Kr, ar] += alpha * (rewR + mR - QR[t, w, o, sg, Kr, ar])
            QB[t, x, th, w, Kd, ab] += alpha * (rewB + mB - QB[t, x, th, w, Kd, ab])
            x, w, Kd, Kr = xn, wn, Kdn, Krn
            op, o = o, on


def train(P, episodes=10**6, seed=0, snapshots=()):
    QR = np.zeros((P.T + 1, P.W + 1, P.X, 3, P.Kr0 + 1, 10))
    QB = np.zeros((P.T + 1, P.X, 2, P.W + 1, P.Kd0 + 1, 9))
    snaps = {}
    done = 0
    marks = sorted(set(list(snapshots) + [episodes]))
    for m in marks:
        n = m - done
        if n > 0:
            _train(QR, QB, n, done, episodes, seed + done, P.X, P.T, P.W, P.vbar, P.tr, P.Kr0, P.Kd0, P.x0,
                   P.xs[0], P.xs[1], P.chi, P.Z, P.adm, P.cr, P.cd)
            done = m
        snaps[m] = (QR.copy(), QB.copy())
    return QR, QB, snaps
