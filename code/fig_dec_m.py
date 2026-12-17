import pickle, numpy as np
from figstyle_m import *
from eng import Params
from det_sim import stream_stats
from analysis import store, cell, key, RES
from cfg import SEL, AUDIT_RHO
from matplotlib.lines import Line2D

# Methods:
# 1. Scenario A test episodes (main store) and observation streams of O1 (detection study, det_A.pkl) with the
#    per-epoch quantities of Lemma 1 computed from the true law of each observation.
# 2. (a) median and interquartile range of the belief in the true intent against F2.
# 3. (b) median and interquartile range of misdirection, excess surprise and deviation of F2, aligned on the
#    first epoch of the cut-over.
# 4. (c) reveal epochs with deviation below 1e-3 nats of F2, F2-A and F1: excess surprise against the lower
#    bound of Lemma 1(e) and the upper bound -ln b.
# 5. (d) deception rate against O1 versus timely certified alarm of O1-FE (alpha = 0.1, alarm by epoch T-2) for
#    seven credibility weights per deception type (store lam, 200 episodes per point).
P = Params('A'); T = P.T
RT = dict(SEL['R1-FE'][1])['rhoth']
SA = store('mainA')
Dd = pickle.load(open(f'{RES}/det_A.pkl', 'rb'))
out = Dd['out']
COLS = ['t', 'b', 'D', 'C', 'Co', 'G', 'BC', 'drift', 'D1', 'cdom', 'lbar', 'r']


def rows(b):
    return np.array([np.r_[row, s['nu']] for s in out[b] for row in s['theory']])


fig, axs = grid_fig(2, 2, h_panel=1.95, wspace=0.26, hspace=0.55, left=0.075)
# (a)
ax = axs[0, 0]
for d, off in (('R1', -0.12), ('R1-FE', 0.0), ('R2-FE', 0.12)):
    arr = np.array([r['bth'] for r in cell(SA, 'A', d, 'B2')['res']])
    c, m, ls, l = OBS[d]
    med_iqr(ax, np.arange(arr.shape[1]), np.maximum(arr, 1e-6), c, m, ls, label=l, off=off)
ax.axvline(T - P.E + 0.5, color='k', lw=0.6, ls=':')
ax.set_yscale('log'); ax.set_ylim(1e-6, 30); ax.set_yticks([1e-6, 1e-4, 1e-2, 1])
ax.set_xlim(-0.4, T + 0.4); ax.set_xticks(range(0, T + 1, 2))
ax.set_xlabel('Epoch $t$'); ax.set_ylabel('Belief in true intent')
ax.legend(loc='upper left', ncol=3, handlelength=1.8)
# (b)
ax = axs[0, 1]
R = rows('B2')
rel = R[:, 0] + 1 - R[:, -1]            # observation epoch relative to the first cut-over observation
ks = np.arange(-5, 4)
for k2, c, ls, m, lab, off in (('G', PAL['blue'], '-', 'o', r'Misdirection $\Gamma_t$', -0.1),
                               ('D', PAL['red'], '--', 's', r'Excess surprise $D_t$', 0.0),
                               ('C', PAL['black'], ':', '^', r'Deviation $C_t$', 0.1)):
    i = COLS.index(k2)
    data = [R[rel == k, i] for k in ks]
    med = np.array([np.median(v) for v in data]); lo = np.array([np.percentile(v, 25) for v in data])
    hi = np.array([np.percentile(v, 75) for v in data])
    ax.errorbar(ks + off, med, yerr=[med - lo, hi - med], color=c, ls=ls, marker=m, ms=3.4, mfc='white', lw=1.0,
                elinewidth=0.6, capsize=1.6, capthick=0.6, label=lab)
ax.axvline(-0.5, color='k', lw=0.6, ls=':')
ax.axhline(0, color='k', lw=0.4)
ax.set_xticks(ks); ax.set_xlim(-5.5, 3.5); ax.set_ylim(-5, 7.5)
ax.set_xlabel('Epoch relative to cut-over'); ax.set_ylabel('Nats per epoch')
ax.legend(loc='upper left', handlelength=1.8)
nrev = {}
# (c)
ax = axs[1, 0]
Pm = []
for b_ in ('B2', 'B2-A', 'B1'):
    Rb = rows(b_)
    msk = (Rb[:, 0] + 1 >= Rb[:, -1]) & (Rb[:, COLS.index('C')] < 1e-3)
    Pm.append(Rb[msk])
Pm = np.vstack(Pm)
bel, Dv, BCf = Pm[:, 1], Pm[:, 2], Pm[:, COLS.index('BC')]
lbv = -2 * np.log(np.sqrt(bel) + np.sqrt(1 - bel) * BCf)
ubv = Pm[:, COLS.index('C')] - np.log(bel)
xlo = 10 ** np.floor(np.log10(bel.min()) - 0.15)
bb = np.logspace(np.log10(xlo), 0, 100)
ax.plot(bb, -np.log(bb), color='k', lw=0.9, ls='--', label=r'Upper bound $-\ln b$')
ax.scatter(bel, Dv, s=9, color=PAL['blue'], marker='o', lw=0, label=r'Excess surprise $D_t$', zorder=4)
ax.scatter(bel, lbv, s=9, facecolor='none', edgecolor=PAL['red'], marker='v', lw=0.5, label='Lower bound, Lemma 1(e)', zorder=3)
ytop = np.ceil(max(-np.log(xlo), Dv.max()) + 0.5)
ax.set_xscale('log'); ax.set_xlim(xlo, 1.5); ax.set_ylim(-0.3, ytop); ax.set_yticks(range(0, int(ytop), 2))
ax.set_xlabel(r'Belief $b=b_{t-1}(\vartheta)$'); ax.set_ylabel('Nats')
ax.legend(loc='upper right', handletextpad=0.3, markerscale=1.4)
print('honest reveal points', len(Dv), 'lower ok', np.mean(Dv >= lbv - 1e-9), 'upper ok', np.mean(Dv <= ubv + 1e-9))
# (d)
ax = axs[1, 1]
L = store('lam')
Ra = ((1 - AUDIT_RHO) ** (-T) - 1) / 0.1; thr = Ra / (1 + Ra)
lams = (0, 0.25, 0.5, 1, 2, 4, 8)
TY = {}
for bt in ('B2', 'B2-A'):
    xs_, ys_ = [], []
    for lam in lams:
        rs1 = L[key('A', None, {'lam': lam}, SEL['R1'], (bt, (('lam', lam),)))]['res']
        rsf = L[key('A', None, {'lam': lam}, SEL['R1-FE'], (bt, (('lam', lam),)))]['res']
        rsc = L[key('A', None, {'lam': lam}, SEL['R2-FE-C'], (bt, (('lam', lam),)))]['res']
        st = stream_stats(P, rsf, AUDIT_RHO, RT)
        tm = np.mean([1 if (np.flatnonzero(s['mu'] >= thr).size and np.flatnonzero(s['mu'] >= thr)[0] + 1 <= T - 2) else 0
                      for s in st])
        dec = np.mean([r['cover'] < 0.5 for r in rs1])
        xs_.append(dec); ys_.append(tm)
        TY[(bt, lam)] = dict(dec=dec, timely=tm, ir_fe=np.mean([r['ir'] for r in rsf]),
                             ir_cc=np.mean([r['ir'] for r in rsc]))
    c, m, l = FLT[bt]
    ax.plot(xs_, ys_, color=c, marker=m, mfc='white', ls='-' if bt == 'B2' else '--',
            label='M-type (%s)' % l if bt == 'B2' else 'A-type (%s)' % l)
    ax.plot(xs_[0], ys_[0], color=c, marker=m, ls='none', ms=4.2)
ax.set_xlabel('Deception rate against O1'); ax.set_ylabel('Timely audit alarm of O1-FE')
ax.set_xlim(0.3, 1.05); ax.set_ylim(-0.05, 1.0)
ax.legend(loc='upper left', handlelength=1.8)
label_panels(fig, axs, ['Belief in the true intent', 'Divergences around the cut-over', 'Excess surprise and its bounds', 'Deception rate versus detection'])
RC = save(fig, 'fig_deception', CHECK)
print(RC)
for k in sorted(TY):
    print(k, {a: round(v, 3) for a, v in TY[k].items()})
