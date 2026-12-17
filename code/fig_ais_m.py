import numpy as np, pickle, torch
from figstyle_m import *
from ais_eval import cm, D, gru_stats, GRUNet, RES
from ais_models import run_filters

F = pickle.load(open(f'{RES}/ais_final.pkl', 'rb'))
A = pickle.load(open(f'{RES}/ais_stats.pkl', 'rb'))
PT = pickle.load(open(f'{RES}/ais_patrol.pkl', 'rb'))
swte = A['sw_te']
gp = GRUNet(); gp.load_state_dict(torch.load(f'{RES}/gru_pred.pt'))
RHO, RT = 1e-3, 0.02
thr_meta = F['res'][(0.1, 'meta')]['thr']
cands = []
for i, s in enumerate(swte):
    if s['geo'] > 100 and len(s['o']) - s['nu'] > 10:
        f = run_filters(cm, s, RHO, RT)
        idx = np.flatnonzero(f['mu'] >= thr_meta)
        if idx.size and idx[0] + 1 >= s['nu'] and idx[0] + 1 - s['nu'] <= 6:
            cands.append((idx[0] + 1 - s['nu'], i))
cands.sort()
ex = swte[cands[0][1]]
f = run_filters(cm, ex, RHO, RT)
g = gru_stats(gp, ex)

# Methods:
# 1. Public AIS records of the Danish Maritime Authority (Kattegat, 2019) in the TrAISformer release; 1,000
#    spliced test switches and 1,593 unmodified test voyages.
# 2. (a) log traffic density of the training voyages, destination clusters and one test switch; (b) beliefs and
#    meta-posterior along this switch (misdirection above 100 deg, detected within 2 h).
# 3. (c) detection probability versus false-alarm rate on the test split; (d) detection probability per class of
#    geometric misdirection at thresholds matched to a 10 % validation false-alarm rate, with binomial 95 % intervals
#    (normal approximation) and small horizontal offsets per detector.
# 4. (e) false-alarm probability of the meta-level versus threshold for tracks sampled from the learned
#    destination model and for real tracks, with the bound of Theorem 1(a).
# 5. (f) patrol vessel heading every 20 min for the destination of highest belief; success = within 5 km of the
#    new destination at the end of the voyage; 129 switches with misdirection above 90 deg.
fig, axs = grid_fig(2, 3, h_panel=1.75, wspace=0.36, hspace=0.56, left=0.07)
# (a)
ax = axs[0, 0]
xs = np.concatenate([t['x'] for t in D['tr']]); ys = np.concatenate([t['y'] for t in D['tr']])
H, xe, ye = np.histogram2d(xs, ys, bins=[110, 185])
ax.imshow(np.log1p(H.T), origin='lower', extent=[xe[0], xe[-1], ye[0], ye[-1]], cmap='Greys', aspect='equal',
          vmin=0, vmax=np.log1p(H).max() * 0.8)
ax.set_aspect('equal', adjustable='datalim')
C = D['C']
for k, (cx, cy) in enumerate(C):
    ax.plot(cx, cy, marker='o', ms=8.5, mfc='white', mec='k', mew=0.7)
    ax.text(cx, cy, '%d' % (k + 1), ha='center', va='center', fontsize=7)
nu = ex['nu']
ax.plot(ex['x'][:nu], ex['y'][:nu], color=PAL['blue'], lw=1.4, label='before')
ax.plot(ex['x'][nu - 1:], ex['y'][nu - 1:], color=PAL['red'], lw=1.4, ls='--', label='after')
ax.plot(ex['x'][nu - 1], ex['y'][nu - 1], marker='D', color='k', ms=3.5, ls='none', label='switch')
ax.set_xlabel('East (km)'); ax.set_ylabel('North (km)')
ax.set_ylim(-12, 290)
ax.set_xlim(-15, 230)
ax.set_xticks([0, 100, 200]); ax.set_yticks([0, 100, 200])
ax.legend(loc='upper right', ncol=1, handlelength=1.4, handletextpad=0.4, fontsize=7)
# (b)
ax = axs[0, 1]
n = len(ex['o']); hrs = np.arange(n) / 3.0 - nu / 3.0
thB = ex['thB']
ax.axvline(0, color='k', lw=0.7, ls=(0, (4, 2)))
ax.plot(hrs, f['b0'][:, thB], color=PAL['orange'], ls='--', label=r'$\mathcal{M}_0$')
ax.plot(hrs, f['bJ'][:, thB], color=PAL['red'], ls='-', lw=1.3, label='Model average')
ax.plot(hrs, g['pd'][:, thB], color=PAL['purple'], ls=':', lw=1.2, label='GRU')
ax.plot(hrs[1:], f['mu'], color='k', lw=0.9, label=r'$\mu_t$')
ax.set_xlabel('Time after switch (h)'); ax.set_ylabel('Probability')
ax.set_ylim(-0.03, 1.5); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.legend(loc='upper left', ncol=2, handlelength=1.8)
# (c)
ax = axs[0, 2]
for d in ('meta', 'cusum', 'surp', 'typ', 'gsurp', 'gflip', 'gsw'):
    rr = np.array([(r[1], r[2]) for r in F['roc'][d]])
    o = np.argsort(rr[:, 0])
    c, m, ls, l = DET[d]
    ax.plot(rr[o, 0], rr[o, 1], color=c, lw=1.3 if d == 'meta' else 0.9, marker=m, markevery=0.2, ms=3.0,
            mfc='white', ls=ls, label=l, zorder=4 if d == 'meta' else 3)
ax.set_xlim(-0.004, 0.2); ax.set_ylim(-0.012, 0.6)
ax.set_xlabel('False-alarm rate'); ax.set_ylabel('Detection probability')
ax.legend(loc='upper left', fontsize=7, handlelength=1.6, ncol=2, columnspacing=0.5)
# (d)
ax = axs[1, 0]
dets = ['meta', 'cusum', 'surp', 'gsurp', 'gflip', 'gsw']
geo = np.asarray(F['geo'])
nst = np.array([np.sum(geo < 15), np.sum((geo >= 15) & (geo < 45)), np.sum((geo >= 45) & (geo < 90)), np.sum(geo >= 90)])
offs = np.linspace(-0.2, 0.2, len(dets))
for k, d in enumerate(dets):
    st = np.asarray(F['res'][(0.1, d)]['strata'], dtype=float)
    hw = 1.96 * np.sqrt(st * (1 - st) / nst)
    c, m, ls, l = DET[d]
    ax.errorbar(np.arange(4) + offs[k], st, yerr=hw, color=c, marker=m, ls=ls, mfc='white' if d != 'meta' else c,
                ms=3.6, lw=1.3 if d == 'meta' else 0.9, elinewidth=0.6, capsize=1.4, label=l)
print('strata n', nst)
ax.set_xticks(range(4)); ax.set_xticklabels(['<15', '15-45', '45-90', '>90'])
ax.set_xlim(-0.35, 3.35); ax.set_ylim(0, 0.75)
ax.set_xlabel('Geometric misdirection (deg)'); ax.set_ylabel('Detection probability')
ax.legend(loc='upper left', fontsize=7, ncol=2, handlelength=1.4, columnspacing=0.5)
# (e)
ax = axs[1, 1]
fc = np.array(F['fa_curve'])
ax.plot(fc[:, 0], fc[:, 3], color='k', ls='--', lw=0.9, label='Bound of Theorem 1(a)')
ax.plot(fc[:, 0], fc[:, 1], color=PAL['red'], marker='o', ms=3.2, mfc='white', label=r'Tracks from $\mathcal{M}_0$')
ax.plot(fc[:, 0], fc[:, 2], color=PAL['blue'], marker='^', ms=3.2, mfc='white', ls='-.', label='Real tracks')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-5, 3); ax.set_xlim(7e-3, 14)
ax.set_xlabel(r'Alarm threshold $\bar R$'); ax.set_ylabel('False-alarm probability')
ax.legend(loc='lower left', handlelength=1.8)
# (f)
ax = axs[1, 2]
sp = PT['speeds']
for src, c, m, ls, l in (('b0', PAL['orange'], '^', '--', r'$\mathcal{M}_0$'), ('bJ', PAL['red'], 'o', '-', 'Model average'),
                         ('pd', PAL['purple'], 's', ':', 'GRU')):
    ax.plot(sp, PT[('switch90', src)], color=c, marker=m, ls=ls, mfc='white', lw=1.3 if src == 'bJ' else 1.0, label=l)
ax.set_xlim(8, 42); ax.set_ylim(0, 1.0)
ax.set_xlabel('Patrol speed (kn)'); ax.set_ylabel('Patrol success')
ax.legend(loc='upper left', handlelength=1.8)
label_panels(fig, axs, ['Traffic and test switch', 'Beliefs along the switch', 'Detection versus false alarm', 'Detection versus misdirection', 'Certified false-alarm bound', 'Patrol positioning'])
RC = save(fig, 'fig_ais', CHECK)
print(RC)
