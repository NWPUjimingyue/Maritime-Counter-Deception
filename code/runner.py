"""Build agents by name and run batches of episodes in parallel."""
import numpy as np, pickle, os, time
from multiprocessing import Pool
from eng import Params, model_R1, model_FE, model_M1only, model_R0
from agents import (HedgeCheck, ObserverAIF, ObserverAleph, ObserverRule, ObserverMARL, ObserverR2, FleetHonest, FleetDPP, FleetAIF, FleetMARL,
                    FleetCover, run_episode)

from paths import RES_SIM as RES
_MARL = {}


def marl_tables(scen, N=None, episodes=10**6, seed=1):
    key = (scen, N, episodes, seed)
    if key not in _MARL:
        f = f'{RES}/marl_{scen}_{N}_{episodes}_{seed}.npz'
        if os.path.exists(f):
            d = np.load(f)
            _MARL[key] = (d['QR'], d['QB'])
        else:
            import marl
            P = Params(scen, N=N)
            QR, QB, _ = marl.train(P, episodes, seed=seed)
            np.savez(f, QR=QR, QB=QB)
            _MARL[key] = (QR, QB)
    return _MARL[key]


def marl_sens(P, tag, episodes=10**6, seed=1):
    """self-play MARL tables trained under the parameters of a sensitivity run (cached by tag)"""
    key = ('sens', tag)
    if key not in _MARL:
        f = f'{RES}/marl_A_sens_{tag}.npz'
        if os.path.exists(f):
            d = np.load(f)
            _MARL[key] = (d['QR'], d['QB'])
        else:
            import marl
            QR, QB, _ = marl.train(P, episodes, seed=seed)
            np.savez(f, QR=QR, QB=QB)
            _MARL[key] = (QR, QB)
    return _MARL[key]


def make_observer(P, spec):
    name, kw = spec[0], dict(spec[1]) if len(spec) > 1 else {}
    gate = kw.pop('gate', None)
    if gate:
        from agents import AlarmGate
        from cfg import SEL, AUDIT_RHO
        inner = (name, tuple(kw.items()))
        return AlarmGate(make_observer(P, inner), P, AUDIT_RHO, dict(SEL['R1-FE'][1])['rhoth'], always=(gate == 2))
    chk = kw.pop('chk', None)
    if chk is not None:
        from agents import HedgeCheck
        base = (name, tuple(kw.items()))
        return HedgeCheck(make_observer(P, base), P, chk)
    H = kw.pop('H', None)
    if name == 'R0':
        return ObserverAIF(P, model_R0(P), H=H, name='R0')
    if name == 'IPOMDP':
        return ObserverAIF(P, model_R1(P), H=H, eta_on=0.0, name='IPOMDP')
    if name == 'R1':
        return ObserverAIF(P, model_R1(P), H=H, eta_on=kw.get('eta_on', 1.0), name='R1')
    if name == 'R1-M1':
        return ObserverAIF(P, model_M1only(P, rhoth=kw.get('rhoth'), varpi=kw.get('varpi')), H=H, name='R1-M1')
    if name == 'R1-FE':
        m = model_FE(P, rho=kw.get('rho'), rhoth=kw.get('rhoth'), varpi=kw.get('varpi'))
        r = ObserverAIF(P, m, H=H, eta_on=kw.get('eta_on', 1.0), name='R1-FE', ood=kw.get('ood'))
        if kw.get('ood') == 'meta':
            r.base = model_R1(P)
        return r
    if name == 'aleph':
        return ObserverAleph(P, delta=kw.get('delta', 0.45), H=H)
    if name in ('sprt', 'hedge', 'late'):
        return ObserverRule(P, name, kw.get('par'))
    if name == 'MARL':
        if 'sens' in kw:
            return ObserverMARL(P, marl_sens(P, kw['sens'])[0])
        QR, QB = marl_tables(P.scen, kw.get('N'), kw.get('episodes', 10**6), kw.get('seed', 1))
        return ObserverMARL(P, QR)
    if name == 'R2':
        return ObserverR2(P, fe=False, H=H)
    if name == 'R2-Mix':
        return ObserverR2(P, fe=True, rho=0.0, rhoth=0.0, varpi=0.0, pi0=kw.get('pi0', 0.5), H=H)
    if name == 'R2-FE':
        return ObserverR2(P, fe=True, rho=kw.get('rho'), rhoth=kw.get('rhoth'), varpi=kw.get('varpi'), H=H)
    raise ValueError(name)


def make_fleet(P, spec, obs_spec=None):
    name, kw = spec[0], dict(spec[1]) if len(spec) > 1 else {}
    if name == 'B0':
        return FleetHonest(P)
    if name == 'DPP':
        return FleetDPP(P)
    if name == 'MARL-B':
        if 'sens' in kw:
            return FleetMARL(P, marl_sens(P, kw['sens'])[1])
        QR, QB = marl_tables(P.scen, kw.get('N'), kw.get('episodes', 10**6), kw.get('seed', 1))
        return FleetMARL(P, QB)
    if name == 'B1':
        return FleetAIF(P, model_R0(P), name='B1', H=kw.get('H'))
    if name in ('B2', 'B2-A'):
        bt = 1 if name == 'B2-A' else kw.get('btype', 0)
        P2 = P
        if name == 'B2-A' or 'kM' in kw or 'lam' in kw:
            P2 = Params(P.scen, N=P.N, **(getattr(P, '_kw', {}) | dict(
                kM=0.0 if name == 'B2-A' else kw.get('kM', P.kM), kA=0.3 if name == 'B2-A' else 0.0,
                lam=kw.get('lam', P.lam))))
        return FleetAIF(P2, model_R1(P2), btype=bt, name=name, H=kw.get('H'), use_dec=kw.get('use_dec', 1))
    if name == 'B2-MA':
        # white-box deceiver: nests the observer's own level-1 model (meta-level or M1-only)
        rs = obs_spec
        if rs is not None and rs[0] == 'R1-FE':
            k = dict(rs[1])
            m = model_FE(P, rho=k.get('rho'), rhoth=k.get('rhoth'), varpi=k.get('varpi'))
        elif rs is not None and rs[0] == 'R1-M1':
            k = dict(rs[1])
            m = model_M1only(P, rhoth=k.get('rhoth'), varpi=k.get('varpi'))
        else:
            m = model_R1(P)
        return FleetAIF(P, m, name='B2-MA', H=kw.get('H'))
    if name == 'feint':
        return FleetCover(P, **kw)
    raise ValueError(name)


def _job(args):
    scen, N, pkw, obs_spec, fleet_spec, n, seed, keep, light = args
    wk = {k[2:]: v for k, v in pkw.items() if k.startswith('w_')}
    mk = {k: v for k, v in pkw.items() if not k.startswith('w_')}
    P = Params(scen, N=N, **mk)
    Pw = Params(scen, N=N, **(mk | wk)) if wk else P
    obs = make_observer(P, obs_spec)
    fleet = make_fleet(Pw if fleet_spec[0] == 'B0' else P, fleet_spec, obs_spec)
    rng = np.random.default_rng(seed)
    out = []
    t0 = time.time()
    for i in range(n):
        r = run_episode(P, obs, fleet, i % 2, rng, keep=keep, Pw=Pw)
        if light:
            r = {k: r[k] for k in ('th', 'ir', 'ps', 'pk', 'det', 'nu', 'cover', 'rs', 'os', 'xs', 'ws', 'ds')
                 if k in r} | \
                {k: r[k] for k in ('mu', 'llr', 'bth') if k in r}
        out.append(r)
    return dict(obs=obs_spec, fleet=fleet_spec, scen=scen, N=N, pkw=pkw, res=out, secs=time.time() - t0)


def run(tasks, procs=2, chunk=None):
    """tasks: list of (scen,N,pkw,red_spec,blue_spec,n,seed,keep,light). Splits n into chunks."""
    jobs = []
    for t in tasks:
        n = t[5]
        c = chunk or n
        k = 0
        while k < n:
            m = min(c, n - k)
            jobs.append(t[:5] + (m, t[6] + 7919 * k) + t[7:])
            k += m
    with Pool(procs) as pool:
        outs = pool.map(_job, jobs, chunksize=1)
    merged = {}
    for o in outs:
        key = (o['scen'], o['N'], tuple(sorted(o['pkw'].items())), str(o['obs']), str(o['fleet']))
        if key not in merged:
            merged[key] = dict(o)
            merged[key]['res'] = list(o['res'])
        else:
            merged[key]['res'] += o['res']
            merged[key]['secs'] += o['secs']
    return merged


def summ(rs):
    ir = np.array([r['ir'] for r in rs])
    pk = np.array([r['pk'] for r in rs])
    return dict(ir=ir.mean(), ir_hw=1.96 * ir.std(ddof=1) / np.sqrt(len(ir)), pk=pk.mean(), n=len(ir))
