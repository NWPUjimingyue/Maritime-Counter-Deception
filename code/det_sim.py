"""Offline detectors and theory quantities on the observation streams of the observer O1."""
import numpy as np


def xlogy(p, q):
    out = np.zeros_like(p)
    m = p > 0
    out[m] = p[m] * (np.log(p[m]) - np.log(np.maximum(q[m], 1e-300)))
    return out


def ent_(p):
    m = p > 0
    return float(-(p[m] * np.log(p[m])).sum())
from eng import Params, model_R1, model_FE, model_M1only, predict


def stream_stats(P, res, rho_a=0.01, rhoth=0.1, varpi=None, theory=False):
    m0 = model_R1(P)
    m1 = model_M1only(P, rhoth=rhoth, varpi=varpi)
    fe = model_FE(P, rho=rho_a, rhoth=rhoth, varpi=varpi)
    out = []
    X = P.X
    for r in res:
        os_, rs, th = r['os'], r['rs'], r['th']
        b0, b1, bj = m0.b0.copy(), m1.b0.copy(), fe.b0.copy()
        bu_R = 0.0                       # uniform alternative Shiryaev odds
        mu, muU, cus, es, llr = [], [], [], [], []
        S = H = 0.0
        typ = []
        wc = we = 0.0
        th_rows = []
        for t in range(P.T):
            rr, o = int(rs[t]), int(os_[t + 1])
            bp0 = predict(b0, m0.Tm[t]); p0 = bp0 @ m0.Om[t + 1, rr]
            bp1 = predict(b1, m1.Tm[t]); p1 = bp1 @ m1.Om[t + 1, rr]
            bpj = predict(bj, fe.Tm[t])
            n0 = fe.nm0
            pj0 = (bpj[:n0] @ fe.Om[t + 1, rr][:n0]) / bpj[:n0].sum()
            pj1 = (bpj[n0:] @ fe.Om[t + 1, rr][n0:]) / bpj[n0:].sum()
            l = np.log(pj1[o]) - np.log(pj0[o])
            llr.append(l)
            if theory:
                q = r['qs'][t]
                pc = np.zeros((2, X))
                bth = np.zeros(2)
                for k in range(2):
                    w = bp0[k * X:(k + 1) * X]
                    bth[k] = w.sum()
                    pc[k] = (w @ m0.Om[t + 1, rr][k * X:(k + 1) * X]) / w.sum()
                bt_prev = (b0 @ m0.thw[t])
                post = np.array([bth[k] * pc[k] / p0 for k in range(2)])  # b_{t+1}(k|o) for all o
                D = float(xlogy(q, p0).sum())
                C = [float(xlogy(q, pc[k]).sum()) for k in range(2)]
                Gam = float(np.sum(np.where(q > 0, q * (np.log(bt_prev[th]) - np.log(np.maximum(post[th], 1e-300))), 0.0)))
                BC = float(np.sum(np.sqrt(pc[0] * pc[1])))
                drift = float(np.sum(np.where(q > 0, q * (np.log(np.maximum(pj1, 1e-300)) - np.log(np.maximum(pj0, 1e-300))), 0.0)))
                D1 = float(xlogy(q, pj1).sum())
                mpos = pc[th] > 1e-12
                cdom = float(np.min(pj1[mpos] / pc[th][mpos]))
                lbar = float(np.max(np.log(np.maximum(pj1, 1e-300)) - np.log(np.maximum(pj0, 1e-300))))
                th_rows.append((t, bt_prev[th], D, C[th], C[1 - th], Gam, BC, drift, D1, cdom, lbar, rr))
            # updates
            b0 = bp0 * m0.Om[t + 1, rr][:, o]; b0 /= b0.sum()
            b1 = bp1 * m1.Om[t + 1, rr][:, o]; b1 /= b1.sum()
            bj = bpj * fe.Om[t + 1, rr][:, o]; bj /= bj.sum()
            mu.append(bj[n0:].sum())
            lu = np.log(1.0 / X) - np.log(p0[o])
            bu_R = np.exp(lu) * (bu_R + rho_a) / (1 - rho_a)
            muU.append(bu_R / (1 + bu_R))
            wc = max(0.0, wc + np.log(p1[o]) - np.log(p0[o]))
            cus.append(wc)
            ent = ent_(p0)
            we = max(0.0, we + (-np.log(p0[o])) - ent)
            es.append(we)
            S += -np.log(p0[o]); H += ent
            typ.append(abs(S - H) / H if t + 1 >= 3 else 0.0)
        d = dict(th=th, nu=r['nu'], mu=np.array(mu), muU=np.array(muU), cusum=np.array(cus), esurp=np.array(es),
                 typ=np.array(typ), llr=np.array(llr), ir=r['ir'])
        if theory:
            d['theory'] = np.array(th_rows)
        out.append(d)
    return out


def alarm(stat, thr):
    idx = np.flatnonzero(stat >= thr)
    return int(idx[0]) + 1 if idx.size else None      # observation index


def delay_curve(honest, dec, key, thrs, P, tl=None):
    """FA prob on honest streams, mean censored delay and timely-detection prob on deceptive streams"""
    tl = P.T - 2 if tl is None else tl
    rows = []
    for thr in thrs:
        fa = np.mean([alarm(s[key], thr) is not None for s in honest])
        dl, tm = [], []
        for s in dec:
            nu = s['nu'] if s['nu'] is not None else 1
            a = alarm(s[key], thr)
            if a is not None and a < nu:       # alarm before the cut-over: counted as miss for delay
                a2 = None
                st = s[key]
                idx = np.flatnonzero(st[nu - 1:] >= thr)
                a2 = int(idx[0]) + nu if idx.size else None
                a = a2
            if a is None:
                dl.append(P.T - nu + 2); tm.append(0)
            else:
                dl.append(a - nu + 1); tm.append(1 if a <= tl else 0)
        rows.append((thr, fa, np.mean(dl), np.mean(tm)))
    return np.array(rows)
