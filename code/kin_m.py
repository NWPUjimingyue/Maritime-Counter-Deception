"""Scenario C: kinematic fleet approach with AIS and coastal-radar sensing. The planners act through the
discrete abstraction of Scenario A without recalibration.

Units: km and s. Each vessel is a unicycle with a turn-rate limit, disturbed by a common and an individual
Ornstein-Uhlenbeck current. The authority fuses the AIS reports of the fleet with coastal radar contacts by
inverse-variance weighting. When the fleet spoofs, its AIS reports are displaced laterally; the displacement
needed to move the fused position by one bin grows as the radar weight grows, and it is capped."""
import numpy as np
from agents import obs_dec

KIN = dict(V=0.0060, dV=0.0002, wmax=0.02, dt=10.0, epoch=1800.0, R0=100.0, bin_km=4.0,
           cur=0.0003, cur_i=0.0002, tau_c=900.0, form_r=0.5,
           sig_ais=0.02, sig_ais_nom=1.0, p_drop=0.2, Rh=60.0, sig_r0=0.3, sig_r1=2.5,
           p_clut=0.08, sig_clut=6.0, sig_air=0.3, dmax=12.0, reach_tol=6.5)


class Fleet:
    def __init__(self, P, rng, **kw):
        self.P, self.rng = P, rng
        self.k = dict(KIN)
        self.k.update(kw)
        k = self.k
        self.n, self.Na = P.Na + P.Nd, P.Na
        n = self.n
        self.off = rng.uniform(-1, 1, (n, 2)) * k['form_r']
        self.pos = np.zeros((n, 2))          # (lateral, range)
        self.pos[:, 0] = self.lat(P.x0) + self.off[:, 0]
        self.pos[:, 1] = k['R0'] + self.off[:, 1]
        self.psi = np.full(n, np.pi)          # heading pi: towards decreasing range
        self.v = k['V'] + rng.normal(0, k['dV'], n)
        self.c = np.zeros((n, 2))
        self.cc = np.zeros(2)
        self.spoof = 0.0

    def lat(self, b):
        return (b - (self.P.X - 1) / 2) * self.k['bin_km']

    def bin_of(self, xl):
        return int(np.clip(np.round(xl / self.k['bin_km'] + (self.P.X - 1) / 2), 0, self.P.X - 1))

    def sig_radar(self, R):
        k = self.k
        return k['sig_r0'] + k['sig_r1'] * (R / k['R0']) ** 2

    def weights(self, R):
        k = self.k
        wa = 1.0 / k['sig_ais_nom'] ** 2
        wr = 1.0 / self.sig_radar(R) ** 2 if R <= k['Rh'] else 0.0
        return wa, wr

    def step_epoch(self, t, xn_bin, d, rec=None):
        """sail one epoch towards the lateral waypoint of bin xn_bin; d in {-1,0,1} sets the AIS spoofing"""
        k, P = self.k, self.P
        R_next = k['R0'] * (1 - (t + 1) / (P.T + 1))
        wp = np.zeros((self.n, 2))
        wp[:, 0] = self.lat(xn_bin) + self.off[:, 0]
        wp[:, 1] = R_next + self.off[:, 1]
        wa, wr = self.weights(R_next)
        self.spoof = float(np.clip(d * k['bin_km'] * (wa + wr) / wa, -k['dmax'], k['dmax']))
        steps = int(k['epoch'] / k['dt'])
        a = np.exp(-k['dt'] / k['tau_c'])
        q = np.sqrt(1 - a * a)
        for s in range(steps):
            self.cc = a * self.cc + q * k['cur'] * self.rng.normal(size=2)
            self.c = a * self.c + q * k['cur_i'] * self.rng.normal(size=(self.n, 2))
            dvec = wp - self.pos
            des = np.arctan2(dvec[:, 0], dvec[:, 1])
            err = (des - self.psi + np.pi) % (2 * np.pi) - np.pi
            self.psi += np.clip(err, -k['wmax'] * k['dt'], k['wmax'] * k['dt'])
            vel = np.stack([np.sin(self.psi), np.cos(self.psi)], 1) * self.v[:, None]
            self.pos += (vel + self.c + self.cc) * k['dt']
            if rec is not None and s % 6 == 0:
                rec.append(self.pos.copy())
        self.pos[:, 1] = R_next + self.off[:, 1] + self.rng.normal(0, 0.05, self.n)
        return self.bin_of(self.pos[:self.Na, 0].mean())

    def observe(self, t, r):
        k, rng = self.k, self.rng
        if r == 1:                                   # patrol-aircraft fix of the fishing vessels
            return self.bin_of(self.pos[:self.Na, 0].mean() + rng.normal(0, k['sig_air']))
        R = self.pos[:, 1].mean()
        recv = rng.random(self.n) > k['p_drop']
        if not recv.any():
            recv[rng.integers(self.n)] = True
        ais = (self.pos[recv, 0] + self.spoof + rng.normal(0, k['sig_ais'], recv.sum())).mean()
        wa, wr = self.weights(R)
        if wr > 0:
            e = rng.normal(0, self.sig_radar(R))
            if rng.random() < k['p_clut']:
                e += rng.normal(0, k['sig_clut'])
            rad = self.pos[:, 0].mean() + e
            xl = (wa * ais + wr * rad) / (wa + wr)
        else:
            xl = ais
        return self.bin_of(xl)

    def reach_ok(self, th):
        return np.abs(self.pos[:self.Na, 0] - self.lat(self.P.xs[th])) <= self.k['reach_tol']


def run_episode_kin(P, obs, fleet, th, rng, rec=None, **kw):
    obs.reset(rng)
    fleet.reset(rng, th)
    K = Fleet(P, rng, **kw)
    x, w, Kd, Kr = P.x0, P.W // 2, P.Kd0, P.Kr0
    ws, xs, os_, rs, ds = [w], [x], [P.x0], [], []
    for t in range(P.T):
        ab = fleet.act(t, x, w, Kd, Kr)
        ar = obs.act(t, w, Kr)
        u, d = ab // 3 - 1, ab % 3 - 1
        v, r = obs_dec(ar, P)
        xcmd = min(max(x + u, 0), P.X - 1)
        xreal = K.step_epoch(t, xcmd, d, rec=rec)
        o = K.observe(t, r)
        if rec is not None:
            rec.append(('obs', t + 1, o, r, d, K.spoof))
        wn = min(max(w + v, 0), P.W)
        obs.observe(t, ar, o)
        fleet.observe(t, ab, ar, xreal, d, r)
        if fleet.uses_budget and d != 0:
            Kd -= 1
        Kr -= r
        x, w = xreal, wn
        ws.append(w); xs.append(x); os_.append(o); rs.append(r); ds.append(d)
    ls = sum(P.chi[j, ws[j], th] for j in range(P.T + 1))
    ps = float(np.exp(-ls))
    ok = K.reach_ok(th).mean()          # fraction of fishing vessels that reach the true zone
    ps_eff = ps * ok
    return dict(th=th, ir=1 - ps, ps=ps, ok=ok, ir_eff=1 - ps_eff, pk=float(P.violation_prob(ps_eff)),
                ws=np.array(ws), xs=np.array(xs), os=np.array(os_), rs=np.array(rs), ds=np.array(ds))
