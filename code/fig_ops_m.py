import numpy as np, pickle
from figstyle_m import *
from paths import RES_AIS as RES

A = pickle.load(open(f'{RES}/ais_stats.pkl', 'rb'))
F = pickle.load(open(f'{RES}/ais_final.pkl', 'rb'))
D = pickle.load(open(f'{RES}/ais_prep.pkl', 'rb'))
C = D['C']
MU = F['mu_thr']                 # certified level alpha = 0.1 as a meta-posterior threshold
CASE = 569                       # test switch with misdirection of 178 deg
SPEED = 30                       # patrol speed (kn)
START = C.mean(0)


def path(bel, speed_kn, start=START):
    step = speed_kn * 1.852 / 3.0
    p = start.copy(); P = [p.copy()]
    for k in range(len(bel)):
        g = C[np.argmax(bel[k])]; d = g - p; n = np.linalg.norm(d)
        p = g.copy() if n <= step else p + d / n * step
        P.append(p.copy())
    return np.array(P)


s, t = A['Sswte'][CASE], A['sw_te'][CASE]
f = s['_f']
nu, thB, n = t['nu'], t['thB'], len(t['o'])
hrs = (np.arange(n) - (nu - 1)) / 3.0                   # hours after the switch, one value per report
idx = np.flatnonzero(f['mu'] >= MU); k_al = idx[idx + 1 >= nu][0] + 1
t_al = hrs[k_al]
SRC = (('b0', PAL['orange'], '^', '--', r'$\mathcal{M}_0$'), ('bJ', PAL['red'], 'o', '-', 'Model average'),
       ('pd', PAL['purple'], 's', ':', 'GRU'))
P = {src: path(f[src], SPEED) for src, *_ in SRC}
print('case: misdirection %.0f deg, %d reports, switch after %.1f h, alarm %.2f h after switch'
      % (t['geo'], n, (nu - 1) / 3.0, t_al))
for src, *_ in SRC:
    dd = np.linalg.norm(P[src] - C[thB], axis=1)
    ins = dd <= 5.0
    j = len(ins) - 1
    while j > 0 and ins[j - 1]: j -= 1
    print(src, 'final distance %.1f km' % dd[-1], 'in position %.2f h before the end' % ((len(ins) - 1 - j) / 3.0) if ins[-1] else 'not in position')

# Methods:
# 1. Public AIS records of the Danish Maritime Authority (Kattegat, 2019) in the TrAISformer release; one spliced test
#    switch with geometric misdirection of 178 deg (test switch 569), reports every 20 min.
# 2. Beliefs of the destination model M0, of the model average of the two-level filter and of the GRU destination
#    head, and the meta-posterior mu_t of the audit filter (switch hazard 1e-3); the certified alarm is the first
#    report after the switch with mu_t at the level of Theorem 1(a) for alpha = 0.1.
# 3. Patrol vessel from the centroid of the six destinations, heading every 20 min at 30 kn for the destination of
#    highest belief; (c) its distance to the new destination, with the 5-km success radius.
# 4. (d) evidence l_t of each report, the log-likelihood ratio of the switching and static models in the filter.
fig, axs = grid_fig(2, 2, w=3.46, h_panel=1.75, wspace=0.50, hspace=0.62, left=0.135, right=0.975)
# (a) map
ax = axs[0, 0]
xs = np.concatenate([q['x'] for q in D['tr']]); ys = np.concatenate([q['y'] for q in D['tr']])
H, xe, ye = np.histogram2d(xs, ys, bins=[110, 185])
ax.imshow(np.log1p(H.T), origin='lower', extent=[xe[0], xe[-1], ye[0], ye[-1]], cmap='Greys', aspect='equal',
          vmin=0, vmax=np.log1p(H).max() * 0.9)
for k, (cx, cy) in enumerate(C):
    ax.plot(cx, cy, marker='o', ms=7.5, mfc='white', mec='k', mew=0.7, zorder=5)
    ax.text(cx, cy, '%d' % (k + 1), ha='center', va='center', fontsize=6.5, zorder=6)
ax.plot(t['x'][:nu], t['y'][:nu], color=PAL['blue'], lw=1.8, label='Before switch')
ax.plot(t['x'][nu - 1:], t['y'][nu - 1:], color='k', lw=1.0, ls=(0, (2.5, 1.2)), label='After switch')
ax.plot(t['x'][k_al], t['y'][k_al], marker='*', ms=8, color='k', ls='none', label='Alarm', zorder=7)
for src, c, m, ls, l in SRC[:2]:
    ax.plot(P[src][:, 0], P[src][:, 1], color=c, ls=ls, lw=1.2)
ax.plot(*START, marker='s', ms=4, color='k', ls='none', zorder=7, label='Patrol start')
fig.canvas.draw()
pos = ax.get_position(); r = (pos.width * fig.get_figwidth()) / (pos.height * fig.get_figheight())
ax.set_ylim(-12, 290); ax.set_xlim(-15, -15 + 302 * r)
ax.set_aspect('equal', adjustable='datalim')
ax.set_xticks([0, 100, 200]); ax.set_yticks([0, 100, 200])
ax.set_xlabel('East (km)'); ax.set_ylabel('North (km)')
# (b) beliefs and audit
ax = axs[0, 1]
for src, c, m, ls, l in SRC:
    ax.plot(hrs, f[src][:, thB], color=c, ls=ls, lw=1.3 if src == 'bJ' else 1.0, label=l)
ax.plot(hrs[1:], f['mu'], color='k', lw=0.9, label=r'$\mu_t$')
ax.axhline(MU, color=PAL['grey'], lw=0.8, ls=(0, (1, 1.2)))
ax.text(-5.4, MU + 0.03, 'Certified level', fontsize=6.5, color=PAL['grey'])
ax.axvline(0, color='k', lw=0.7, ls=(0, (4, 2)))
ax.plot(t_al, f['mu'][k_al - 1], marker='*', ms=8, color='k', ls='none')
ax.set_xlabel('Time after switch (h)'); ax.set_ylabel('Belief in new destination')
ax.set_ylim(-0.03, 1.55); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlim(-6, hrs[-1] + 0.3)
ax.legend(loc='upper left', ncol=2, fontsize=6.5, handlelength=1.8, columnspacing=0.6)
# (c) patrol distance to the new destination
ax = axs[1, 0]
hp = (np.arange(n + 1) - (nu - 1)) / 3.0
for src, c, m, ls, l in SRC:
    ax.plot(hp, np.linalg.norm(P[src] - C[thB], axis=1), color=c, ls=ls, lw=1.3 if src == 'bJ' else 1.0, label=l)
ax.axhline(5, color=PAL['grey'], lw=0.8, ls=(0, (1, 1.2)))
ax.text(-5.4, 14, '5 km', fontsize=6.5, color=PAL['grey'])
ax.axvline(0, color='k', lw=0.7, ls=(0, (4, 2)))
ax.axvline(t_al, color='k', lw=0.7, ls='-.')
ax.set_xlabel('Time after switch (h)'); ax.set_ylabel('Distance to new destination (km)')
w = hp >= -6
ymax = max(np.linalg.norm(P[src][w] - C[thB], axis=1).max() for src, *_ in SRC)
ax.set_xlim(-6, hp[-1] + 0.3); ax.set_ylim(0, ymax * 1.45)
ax.legend(loc='upper left', fontsize=6.5, handlelength=1.8)
# (d) evidence of each report
ax = axs[1, 1]
ell = f['llr']
from matplotlib.patches import Patch
cols = np.where(np.arange(1, n) >= nu, PAL['red'], PAL['blue'])
ax.bar(hrs[1:], ell, width=0.28, color=cols, edgecolor='k', linewidth=0.25)
ax.axvline(0, color='k', lw=0.7, ls=(0, (4, 2)))
ax.axhline(0, color='k', lw=0.6)
ax.axvline(t_al, color='k', lw=0.7, ls='-.')
ax.set_xlabel('Time after switch (h)'); ax.set_ylabel(r'Evidence $\ell_t$ (nats)')
lo, hi = ell.min(), ell.max()
ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.55 * (hi - lo)); ax.set_xlim(-6, hrs[-1] + 0.3)
ax.legend(handles=[Patch(facecolor=PAL['blue'], edgecolor='k', lw=0.25, label='Before switch'), Patch(facecolor=PAL['red'], edgecolor='k', lw=0.25, label='After switch')], loc='upper left', fontsize=6.5, handlelength=1.4)
label_panels(fig, axs, ['Vessel track and patrol paths', 'Beliefs and audit', 'Patrol distance', 'Evidence of each report'])
RC = save(fig, 'fig_ops', CHECK)
print(RC)
