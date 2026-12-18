import numpy as np, pickle
from figstyle_m import *

from paths import RES_AIS as RES
F = pickle.load(open(f'{RES}/ais_final.pkl', 'rb'))
VPD = 1593 / 11.0                # unmodified test voyages per day (21 to 31 March 2019)

# Methods:
# 1. Public AIS records of the Danish Maritime Authority (Kattegat, 2019) in the TrAISformer release; 1,000
#    spliced test switches and 1,593 unmodified test voyages.
# 2. (a) detection probability versus false-alarm rate on the test split; the top axis converts the false-alarm
#    rate into alarms per day for the 1,593 unmodified test voyages of 11 days.
# 3. (b) detection probability per class of
#    geometric misdirection at thresholds matched to a 10 % validation false-alarm rate, with binomial 95 % intervals
#    (normal approximation) and small horizontal offsets per detector.
# 4. (c) false-alarm probability of the meta-level versus threshold for tracks sampled from the learned
#    destination model and for real tracks, with the bound of Theorem 1(a).
# 5. (d) detection probability at the matched 10 % false-alarm rate versus the number of training voyages
#    (100 to 10,605) for the meta-level and the two GRU detectors (stored data-efficiency runs).
fig, axs = grid_fig(1, 4, h_panel=1.6, wspace=0.42, left=0.055)
# (a)
ax = axs[0, 0]
for d in ('meta', 'cusum', 'surp', 'typ', 'gsurp', 'gflip', 'gsw'):
    rr = np.array([(r[1], r[2]) for r in F['roc'][d]])
    o = np.argsort(rr[:, 0])
    c, m, ls, l = DET[d]
    ax.plot(rr[o, 0], rr[o, 1], color=c, lw=1.3 if d == 'meta' else 0.9, marker=m, markevery=0.2, ms=3.0,
            mfc='white', ls=ls, label=l, zorder=4 if d == 'meta' else 3)
ax.set_xlim(-0.004, 0.2); ax.set_ylim(-0.012, 0.78)
ax.set_xlabel('False-alarm rate'); ax.set_ylabel('Detection probability')
ax.legend(loc='upper left', fontsize=6.3, handlelength=1.3, ncol=2, columnspacing=0.3, handletextpad=0.3, borderaxespad=0.2)
top = ax.secondary_xaxis('top', functions=(lambda x: x * VPD, lambda y: y / VPD))
top.set_xlabel('Alarms per day', fontsize=FS); top.set_xticks([0, 10, 20, 30])
# (b)
ax = axs[0, 1]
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
ax.set_xlim(-0.35, 3.35); ax.set_ylim(0, 0.82)
ax.set_xlabel('Geometric misdirection (deg)'); ax.set_ylabel('Detection probability')
ax.legend(loc='upper left', fontsize=6.3, ncol=2, handlelength=1.3, columnspacing=0.3, handletextpad=0.3, borderaxespad=0.2)
# (c)
ax = axs[0, 2]
fc = np.array(F['fa_curve'])
ax.plot(fc[:, 0], fc[:, 3], color='k', ls='--', lw=0.9, label='Bound of Theorem 1(a)')
ax.plot(fc[:, 0], fc[:, 1], color=PAL['red'], marker='o', ms=3.2, mfc='white', label=r'Tracks from $\mathcal{M}_0$')
ax.plot(fc[:, 0], fc[:, 2], color=PAL['blue'], marker='^', ms=3.2, mfc='white', ls='-.', label='Real tracks')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(4e-6, 3); ax.set_xlim(6e-3, 14)
ax.set_xlabel(r'Alarm threshold $\bar R$'); ax.set_ylabel('False-alarm probability')
ax.legend(loc='lower left', handlelength=1.8)
# (d)
ax = axs[0, 3]
EF = F['eff']
nv = [e['n'] for e in EF]
for d in ('meta', 'gflip', 'gsw'):
    c, m, ls, l = DET[d]
    ax.plot(nv, [e[d] for e in EF], color=c, marker=m, ls=ls, mfc='white' if d != 'meta' else c,
            lw=1.3 if d == 'meta' else 0.9, ms=3.6, label=l)
ax.set_xscale('log'); ax.set_xlim(70, 1.6e4); ax.set_ylim(0, 0.4)
ax.set_xlabel('Training voyages'); ax.set_ylabel('Detection probability')
ax.legend(loc='upper left', fontsize=6.3, handlelength=1.6)
label_panels(fig, axs, ['Detection versus false alarm', 'Detection versus misdirection', 'Certified false-alarm bound', 'Training data'])
RC = save(fig, 'fig_ais', CHECK)
print(RC)
