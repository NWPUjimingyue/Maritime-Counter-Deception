import pickle, numpy as np
from figstyle_m import *
from eng import Params
from det_sim import stream_stats, delay_curve
from analysis import store, cell, RES
from cfg import SEL, AUDIT_RHO

# Methods:
# 1. Scenario A observation streams of O1 (3,000 honest episodes against F0 and 1,000 per deceiver; det_A.pkl)
#    and test episodes of O1-FE (main store).
# 2. (a) audit log-odds of O1-FE with the audit hazard, 25 episodes and the median against F0 and F2; certified
#    threshold for alpha = 0.1.
# 3. (b) all reveal epochs of F2, F2-A and F1, binned into deciles of the bound of Theorem 2(a) per deceiver:
#    median evidence drift of the meta-level (markers) and its 5-95% range (bars) against the median bound.
# 4. (c) timely detection (alarm by epoch T-2) of F2 versus false-alarm probability over 3,000 honest episodes,
#    for five detectors on the same streams.
# 5. (d) empirical false-alarm probability and timely detection at the certified thresholds R_alpha.
P = Params('A'); T = P.T
RT = dict(SEL['R1-FE'][1])['rhoth']
SA = store('mainA')
Dd = pickle.load(open(f'{RES}/det_A.pkl', 'rb'))
res, out = Dd['res'], Dd['out']
COLS = ['t', 'b', 'D', 'C', 'Co', 'G', 'BC', 'drift', 'D1', 'cdom', 'lbar', 'r']
Ra = ((1 - AUDIT_RHO) ** (-T) - 1) / 0.1
fig, axs = grid_fig(2, 2, h_panel=1.95, wspace=0.26, hspace=0.55, left=0.075)
# (a)
ax = axs[0, 0]
for b, ls in (('B0', '--'), ('B2', '-')):
    c, m, l = FLT[b]
    st = stream_stats(P, cell(SA, 'A', 'R1-FE', b)['res'][:200], AUDIT_RHO, RT)
    lo = np.array([np.log(np.clip(s['mu'], 1e-12, 1 - 1e-12)) - np.log(np.clip(1 - s['mu'], 1e-12, 1)) for s in st])
    for k in range(25):
        ax.plot(np.arange(1, T + 1), lo[k], color=c, lw=0.35)
    ax.plot(np.arange(1, T + 1), np.median(lo, 0), color=c, lw=1.5, ls=ls, label='Median, %s' % l)
ax.axhline(np.log(Ra), color=PAL['red'], lw=0.9, ls=(0, (1, 1.2)), label=r'Threshold $\ln R_\alpha$')
ax.set_xlim(0.7, T + 0.3); ax.set_xticks(range(1, T + 1))
ax.set_xlabel('Epoch $t$'); ax.set_ylabel(r'Audit log-odds $\ln R^{\mathrm{a}}_t$')
ax.set_ylim(-6, 8)
ax.legend(loc='upper left', handlelength=1.8)
# (b)
ax = axs[0, 1]
X, Y, BX, BY = [], [], [], []
for b in ('B2', 'B2-A', 'B1'):
    Rr = np.array([np.r_[row, s['nu']] for s in out[b] for row in s['theory']])
    msk = Rr[:, 0] + 1 >= Rr[:, -1]
    xb = -Rr[msk, COLS.index('G')] + np.log(np.maximum(Rr[msk, COLS.index('cdom')], 1e-300))
    yb = Rr[msk, COLS.index('drift')]
    c, m, l = FLT[b]
    edges = np.quantile(xb, np.linspace(0, 1, 11))
    k = np.clip(np.searchsorted(edges, xb, side='right') - 1, 0, 9)
    xm = np.array([np.median(xb[k == i]) for i in range(10)])
    ym = np.array([np.median(yb[k == i]) for i in range(10)])
    lo = np.array([np.quantile(yb[k == i], 0.05) for i in range(10)])
    hi = np.array([np.quantile(yb[k == i], 0.95) for i in range(10)])
    ax.errorbar(xm, ym, yerr=[ym - lo, hi - ym], color=c, marker=m, ms=4, mfc='white', mec=c, lw=1.0,
                elinewidth=0.7, capsize=1.8, label=l)
    X.append(xb); Y.append(yb); BX += list(xm); BY += list(lo) + list(hi)
X, Y = np.concatenate(X), np.concatenate(Y)
ax.plot([-20, 8], [-20, 8], color='k', lw=0.9, ls='--', label='Drift = bound')
ax.set_xlim(np.floor(min(BX)) - 0.5, max(BX) + 0.8); ax.set_ylim(min(BY) - 0.6, max(BY) + 0.8)
ax.set_xlabel(r'Bound $-\Gamma_t-\delta_t$ (nats)'); ax.set_ylabel(r'Evidence drift $\mathbb{E}_{q_t}[\ell_t]$ (nats)')
ax.legend(loc='upper left', handlelength=1.6)
print('drift>=bound', np.mean(Y >= X - 1e-9), Y.size, 'bound>0 share', np.mean(X > 0))
# (c)
ax = axs[1, 0]
for k, dk in (('mu', 'meta'), ('cusum', 'cusum'), ('muU', 'unif'), ('esurp', 'esurp'), ('typ', 'typ')):
    cc = res[k]['B2']
    o = np.argsort(cc[:, 1])
    c, m, ls, l = DET[dk]
    ax.plot(cc[o, 1], cc[o, 3], color=c, marker=m, markevery=0.12, ms=3.3, mfc='white', ls=ls, label=l,
            lw=1.3 if dk == 'meta' else 0.9, zorder=4 if dk == 'meta' else 3)
ax.set_xscale('log'); ax.set_xlim(7e-4, 0.35); ax.set_ylim(0, 1.05)
ax.set_xlabel('False-alarm probability'); ax.set_ylabel('Timely detection of F2')
ax.legend(loc='lower right', handlelength=1.8)
# (d)
ax = axs[1, 1]
al = [0.01, 0.02, 0.05, 0.1, 0.2]
fas, tms = [], {b: [] for b in ('B2', 'B2-A', 'B1', 'DPP')}
for a in al:
    Ra_ = ((1 - AUDIT_RHO) ** (-T) - 1) / a
    th = Ra_ / (1 + Ra_)
    fas.append(np.mean([s['mu'].max() >= th for s in out['B0']]))
    for b in tms:
        tms[b].append(delay_curve(out['B0'], out[b], 'mu', [th], P)[0][3])
ax.plot(al, al, color='k', ls='--', lw=0.9, label=r'Level $\alpha$')
ax.plot(al, fas, color=PAL['grey'], marker='x', ms=3.8, label='False alarm')
for b, v in tms.items():
    c, m, l = FLT[b]
    ax.plot(al, v, color=c, marker=m, mfc='white', ls='-', label='Timely, %s' % l)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(3e-5, 5); ax.set_xlim(8e-3, 0.25)
ax.set_xlabel(r'Certified level $\alpha$'); ax.set_ylabel('Probability')
ax.legend(loc='lower right', ncol=2, handlelength=1.6, columnspacing=0.6)
label_panels(fig, axs, ['Audit log-odds', 'Evidence drift and its bound', 'Comparison of detectors', 'Certified thresholds'])
RC = save(fig, 'fig_detection', CHECK)
print(RC)
print('FA at alpha', dict(zip(al, np.round(fas, 4))), {b: np.round(v, 3) for b, v in tms.items()})
