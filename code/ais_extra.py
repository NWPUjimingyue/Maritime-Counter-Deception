from paths import RES_AIS
import numpy as np, pickle, time, torch
from ais_eval import (cm, D, MINLEN, train_pred_gru, train_switch_gru, gru_stats, feats, evaluate, DETS)
from ais_models import CountModel, run_filters, det_stats, NO, NTH
from ais_prep import splice, grid, block, LAT0, LAT1, LON0, LON1, KM_LAT, KM_LON
F = pickle.load(open(RES_AIS + '/ais_fit.pkl', 'rb'))
from paths import RES_AIS as RES
RHO, RT = 1e-3, 0.02
A = pickle.load(open(f'{RES}/ais_stats.pkl', 'rb'))
va, te, swva, swte = A['va'], A['te'], A['sw_va'], A['sw_te']
t0 = time.time()


def model_stats(model, tracks):
    out = []
    for t in tracks:
        f = run_filters(model, t, RHO, RT)
        s = det_stats(f)
        s['_f'] = dict(b0=f['b0'], b1=f['b1'], bJ=f['bJ'], mu=f['mu'], nll0=f['nll0'])
        out.append(s)
    return out


# 1. recompute model-based detectors with the validated switch rate
Sva, Sswva, Ste, Sswte = A['Sva'], A['Sswva'], A['Ste'], A['Sswte']
for S, tr in ((Sva, va), (Sswva, swva), (Ste, te), (Sswte, swte)):
    M = model_stats(cm, tr)
    for s, m in zip(S, M):
        for k in ('meta', 'cusum', 'typ', 'surp'):
            s[k] = m[k]
        s['_f'].update(m['_f'])
print('restats %.0fs' % (time.time() - t0), flush=True)

geo = np.array([s['geo'] for s in swte])
strata = [(0, 15), (15, 45), (45, 90), (90, 181)]
res = {}
for alpha in (0.05, 0.10):
    for d in DETS:
        mx = np.array([s[d].max() for s in Sva])
        thr = np.quantile(mx, 1 - alpha)
        fa, h, dl, cs = evaluate(Ste, Sswte, swte, d, thr + 1e-12)
        st = [h[(geo >= a) & (geo < b)].mean() for a, b in strata]
        res[(alpha, d)] = dict(thr=thr, fa=fa, pd=h.mean(), delay=dl.mean() / 3 if dl.size else np.nan,
                               cens=cs.mean() / 3, strata=st, hits=h)
        print(alpha, d, 'FA %.3f PD %.3f cens %.2fh strata %s' % (fa, h.mean(), cs.mean() / 3, np.round(st, 3)))
roc = {}
for d in DETS:
    mx = np.array([s[d].max() for s in Ste])
    thrs = np.unique(np.quantile(mx, np.linspace(0.6, 1, 161)))
    rr = []
    for thr in thrs:
        fa, h, dl, cs = evaluate(Ste, Sswte, swte, d, thr)
        rr.append((thr, fa, h.mean(), cs.mean() / 3, [h[(geo >= a) & (geo < b)].mean() for a, b in strata]))
    roc[d] = rr

# 2. certified threshold (Theorem 2a) on real tracks and on tracks sampled from M0
T = 71
alpha = 0.10
Ra = ((1 - RHO) ** (-T) - 1) / alpha
mu_thr = Ra / (1 + Ra)
fa_real = np.mean([s['meta'].max() >= mu_thr for s in Ste])
_, hc, _, _ = evaluate(Ste, Sswte, swte, 'meta', mu_thr)
rng = np.random.default_rng(11)
spd_km = np.array([1.5, 7.5, 15.0]) * 1.852 / 3.0      # km per 20 min
sims = []
for i in range(3000):
    t = te[i % len(te)]
    x, y, o = t['x'][0], t['y'][0], int(t['o'][0])
    z, b = int(t['z'][0]), int(t['blk'][0])
    th = rng.choice(NTH, p=cm.st[b])
    xs, ys, os_, zs, bs = [x], [y], [o], [z], [b]
    for k in range(1, T + 1):
        E = cm.emis(z, o)[th]
        o = int(rng.choice(NO, p=E))
        sec, sp = o // 3, o % 3
        ang = np.deg2rad(sec * 22.5)
        x = float(np.clip(x + spd_km[sp] * np.sin(ang), 0, (LON1 - LON0) * KM_LON - 1e-3))
        y = float(np.clip(y + spd_km[sp] * np.cos(ang), 0, (LAT1 - LAT0) * KM_LAT - 1e-3))
        z = min(int(grid(np.array([x]), np.array([y]))[0]), F['nz'] - 1)
        b = min(int(block(np.array([x]), np.array([y]))[0]), F['nb'] - 1)
        xs.append(x); ys.append(y); os_.append(o); zs.append(z); bs.append(b)
    tr = dict(x=np.array(xs), y=np.array(ys), o=np.array(os_), z=np.array(zs), blk=np.array(bs))
    sims.append(run_filters(cm, tr, RHO, RT)['mu'].max())
fa_sim = np.mean(np.array(sims) >= mu_thr)
fa_curve = []
for Rq in np.logspace(-2, 1, 13):
    th_ = Rq / (1 + Rq)
    fa_curve.append((Rq, np.mean(np.array(sims) >= th_), np.mean([s['meta'].max() >= th_ for s in Ste]),
                     min(1.0, ((1 - RHO) ** (-T) - 1) / Rq)))
print('certified R %.3f mu %.3f FA real %.3f sim %.3f PD %.3f' % (Ra, mu_thr, fa_real, fa_sim, hc.mean()), flush=True)

# 3. belief recovery: probability assigned to / accuracy on the new destination after the switch
rec = {k: np.zeros(13) for k in ('M0', 'M1', 'avg', 'GRU')}
cnt = np.zeros(13)
for s, t in zip(Sswte, swte):
    f = s['_f']
    for j in range(13):
        k = t['nu'] - 1 + j
        if k >= len(t['o']):
            break
        cnt[j] += 1
        rec['M0'][j] += np.argmax(f['b0'][k]) == t['thB']
        rec['M1'][j] += np.argmax(f['b1'][k]) == t['thB']
        rec['avg'][j] += np.argmax(f['bJ'][k]) == t['thB']
        rec['GRU'][j] += np.argmax(f['pd'][k]) == t['thB']
rec = {k: v / np.maximum(cnt, 1) for k, v in rec.items()}
print({k: np.round(v[[0, 3, 6, 12]], 3) for k, v in rec.items()}, flush=True)
# destination accuracy on plain test tracks vs fraction of track
acc = {k: [] for k in ('M0', 'GRU')}
for s, t in zip(Ste, te):
    n = len(t['o'])
    for k, key in (('M0', 'b0'), ('GRU', 'pd')):
        acc[k].append([np.argmax(s['_f'][key][int(fr * (n - 1))]) == t['dest'] for fr in np.linspace(0, 1, 11)])
acc = {k: np.mean(v, 0) for k, v in acc.items()}
nll = dict(M0=np.mean(np.concatenate([s['_f']['nll0'] for s in Sva])),
           GRU=np.mean(np.concatenate([s['_f']['nllg'] for s in Sva])))
print('acc half', {k: round(v[5], 3) for k, v in acc.items()}, 'nll', nll, flush=True)

# 4. data efficiency: counting model vs GRU detectors trained on subsets
eff = []
tr_all = D['tr']
for n in (100, 300, 1000, 3000, 10605):
    rs = np.random.default_rng(n)
    sub = [tr_all[i] for i in rs.choice(len(tr_all), n, replace=False)]
    cmn = CountModel(sub, F['nz'], F['nb'], *F['best'][1:])
    Sp = [det_stats(run_filters(cmn, t, RHO, RT)) for t in va]
    Ss = [det_stats(run_filters(cmn, t, RHO, RT)) for t in swva]
    Spt = [det_stats(run_filters(cmn, t, RHO, RT)) for t in te]
    Sst = [det_stats(run_filters(cmn, t, RHO, RT)) for t in swte]
    row = dict(n=n)
    thr = np.quantile([s['meta'].max() for s in Sp], 0.9)
    row['meta'] = evaluate(Spt, Sst, swte, 'meta', thr + 1e-12)[1].mean()
    ep = max(8, int(8 * 10605 / n / 4)) if n < 10605 else 8
    ep = min(ep, 60)
    gp = train_pred_gru(sub, epochs=ep, seed=1)
    swsub = splice(sub, D['C'], min(6000, max(200, 3 * n)), seed=n)
    gs = train_switch_gru(swsub, sub, epochs=ep, seed=1)
    for key in ('gflip', 'gsw'):
        def stat(t):
            if key == 'gflip':
                return gru_stats(gp, t)['gflip']
            with torch.no_grad():
                return torch.sigmoid(gs(torch.tensor(feats(t))[None])[0, 1:, 0]).numpy()
        Gp = [{key: stat(t)} for t in va]
        Gpt = [{key: stat(t)} for t in te]
        Gst = [{key: stat(t)} for t in swte]
        thr = np.quantile([s[key].max() for s in Gp], 0.9)
        row[key] = evaluate(Gpt, Gst, swte, key, thr + 1e-12)[1].mean()
    eff.append(row)
    print(row, '%.0fs' % (time.time() - t0), flush=True)

pickle.dump(dict(res=res, roc=roc, geo=geo, strata=strata, Ra=Ra, mu_thr=mu_thr, fa_real=fa_real, fa_sim=fa_sim,
                 pd_cert=hc.mean(), fa_curve=fa_curve, rec=rec, acc=acc, nll=nll, eff=eff,
                 nparams=A['nparams']), open(f'{RES}/ais_final.pkl', 'wb'))
print('done')
