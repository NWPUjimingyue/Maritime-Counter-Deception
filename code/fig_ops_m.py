import numpy as np, pickle
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Affine2D
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from figstyle_m import *

from paths import RES_AIS as RES
A = pickle.load(open(f'{RES}/ais_stats.pkl', 'rb'))
F = pickle.load(open(f'{RES}/ais_final.pkl', 'rb'))
D = pickle.load(open(f'{RES}/ais_prep.pkl', 'rb'))
PT = pickle.load(open(f'{RES}/ais_patrol.pkl', 'rb'))
import os
if not os.path.exists(f'{RES}/kattegat_land.npz'):      # 1-km GLOBE land mask on the AIS km grid
    from global_land_mask import globe
    _lat = np.linspace(55.45, 58.05, 700); _lon = np.linspace(10.22, 13.08, 600)
    _LO, _LA = np.meshgrid(_lon, _lat)
    np.savez_compressed(f'{RES}/kattegat_land.npz', land=globe.is_land(_LA, _LO), X=(_LO - 10.3) * 111.2 * np.cos(np.deg2rad(56.75)),
                        Y=(_LA - 55.5) * 111.2, lat=_lat, lon=_lon)
LM = np.load(f'{RES}/kattegat_land.npz')
C = D['C']
MU = F['mu_thr']                 # certified level alpha = 0.1 as a meta-posterior threshold
CASE = 569                       # test switch with misdirection of 178 deg
SPEED = 30                       # patrol speed (kn)
START = C.mean(0)
SEA, LAND, COAST = '#D6E6F2', '#B9B2A3', '#6B6459'


def path(bel, speed_kn, start=START):
    step = speed_kn * 1.852 / 3.0
    p = start.copy(); P = [p.copy()]
    for k in range(len(bel)):
        g = C[np.argmax(bel[k])]; d = g - p; n = np.linalg.norm(d)
        p = g.copy() if n <= step else p + d / n * step
        P.append(p.copy())
    return np.array(P)


def hull(scale=1.0):
    v = np.array([[0, 1.0], [0.38, 0.35], [0.38, -0.85], [-0.38, -0.85], [-0.38, 0.35], [0, 1.0]]) * scale
    return Path(v, [Path.MOVETO] + [Path.LINETO] * 4 + [Path.CLOSEPOLY])


def ship(ax, x, y, heading_deg, color, size, z=8):
    m = MarkerStyle(hull(), transform=Affine2D().rotate_deg(-heading_deg))
    ax.plot(x, y, marker=m, ms=size, color=color, mec='k', mew=0.6, ls='none', zorder=z)


s, t = A['Sswte'][CASE], A['sw_te'][CASE]
f = s['_f']
nu, thA, thB, n = t['nu'], t['thA'], t['thB'], len(t['o'])
k0 = nu - 1                                              # report index of the switch
hrs = (np.arange(n) - k0) / 3.0
idx = np.flatnonzero(f['mu'] >= MU); k_al = idx[idx + 1 >= nu][0] + 1
t_al = hrs[k_al]
SRC = (('b0', PAL['orange'], '^', '--', r'$\mathcal{M}_0$'), ('bJ', PAL['red'], 'o', '-', 'Model average'),
       ('pd', PAL['purple'], 's', ':', 'GRU'))
P = {src: path(f[src], SPEED) for src, *_ in SRC}
snaps = [k0 - 6, k0, k_al, n - 1]
print('case: misdirection %.0f deg, %d reports, switch after %.1f h, alarm %.2f h after switch; snapshots at %s h'
      % (t['geo'], n, k0 / 3.0, t_al, np.round(hrs[snaps], 2)))
for src, *_ in SRC:
    dd = np.linalg.norm(P[src] - C[thB], axis=1)
    print(src, 'final distance %.1f km' % dd[-1])

# Methods:
# 1. Public AIS records of the Danish Maritime Authority (Kattegat, 2019) in the TrAISformer release; land from the
#    global 1-km land mask (package global-land-mask) on the same equirectangular km grid as the AIS positions.
# 2. One spliced test switch (569) with geometric misdirection of 178 deg, reports every 20 min; snapshots 2 h before
#    the switch, at the switch, at the certified alarm and at the end of the voyage.
# 3. Patrol vessel from the centroid of the six destinations, heading every 20 min at 30 kn for the destination of
#    highest belief of M0 or of the model average of the two-level filter; insets: model-average destination beliefs.
# 4. (e) beliefs in the new destination and audit meta-posterior mu_t with the level of Theorem 1(a) for alpha = 0.1;
#    (f) patrol distance to the new destination; (g) evidence l_t of each report; (h) patrol success on the 129
#    switches with misdirection above 90 deg versus patrol speed (stored patrol results).
W = TW
fig = plt.figure(figsize=(W, 4.78))
gs = fig.add_gridspec(2, 4, height_ratios=[1.38, 0.86], left=0.055, right=0.99, top=0.952, bottom=0.088,
                      wspace=0.36, hspace=0.38)
axs = np.array([[fig.add_subplot(gs[i, j]) for j in range(4)] for i in range(2)])
xs_all = np.concatenate([q['x'] for q in D['tr'][:4000]]); ys_all = np.concatenate([q['y'] for q in D['tr'][:4000]])
H, xe, ye = np.histogram2d(xs_all, ys_all, bins=[120, 200], range=[[-5, 170], [-6, 284]])
lanes = np.ma.masked_less(np.log1p(H.T), 0.5)
TIT = [r'$t=-2$ h, approach', r'$t=0$, course reversal', r'$t=+%.1f$ h, audit alarm' % t_al,
       r'$t=+%.1f$ h, arrival' % hrs[-1]]
for j, k in enumerate(snaps):
    ax = axs[0, j]
    ax.set_facecolor(SEA)
    ax.contourf(LM['X'], LM['Y'], LM['land'].astype(float), levels=[0.5, 1.5], colors=[LAND], zorder=1)
    ax.contour(LM['X'], LM['Y'], LM['land'].astype(float), levels=[0.5], colors=[COAST], linewidths=0.4, zorder=2)
    ax.imshow(lanes, origin='lower', extent=[-5, 170, -6, 284], cmap='Greys', vmin=0, vmax=lanes.max() * 1.6,
              alpha=0.85, zorder=2, interpolation='bilinear')
    for q, (cx, cy) in enumerate(C):
        ec = PAL['red'] if q == thB else 'k'
        ax.plot(cx, cy, marker='o', ms=7.0, mfc='white', mec=ec, mew=1.0 if q == thB else 0.6, zorder=6)
        ax.text(cx, cy, '%d' % (q + 1), ha='center', va='center', fontsize=6.0, zorder=7)
    kk = min(k, nu - 1)
    ax.plot(t['x'][:kk + 1], t['y'][:kk + 1], color=PAL['blue'], lw=1.6, zorder=4)
    if k >= nu - 1:
        ax.plot(t['x'][nu - 1:k + 1], t['y'][nu - 1:k + 1], color='k', lw=1.1, ls=(0, (2.5, 1.2)), zorder=4)
    for src, c, m, ls, l in SRC[:2]:
        Pp = P[src][:k + 2]
        ax.plot(Pp[:, 0], Pp[:, 1], color=c, ls=ls, lw=1.0, zorder=5)
        d = Pp[-1] - Pp[-2] if len(Pp) > 1 and np.linalg.norm(Pp[-1] - Pp[-2]) > 1e-6 else C[thB] - Pp[-1]
        ship(ax, Pp[-1][0], Pp[-1][1], np.degrees(np.arctan2(d[0], d[1])), c, 9.5, z=9)
    ship(ax, t['x'][k], t['y'][k], t['cog'][k], PAL['blue'], 13, z=10)
    if k >= k_al:
        ax.plot(t['x'][k_al], t['y'][k_al], marker='*', ms=9, color='k', mec='white', mew=0.4, ls='none', zorder=11)
    ax.set_xlim(-5, 170); ax.set_ylim(-6, 284)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([0, 50, 100, 150]); ax.set_yticks([0, 100, 200])
    ax.tick_params(labelsize=7)
    if j == 0:
        ax.set_ylabel('North (km)')
    ax.set_xlabel('East (km)')
    ax.grid(False)
    # inset: destination beliefs of the model average
    ins = ax.inset_axes([0.60, 0.69, 0.36, 0.27])
    b = f['bJ'][k]
    cols = [PAL['red'] if q == thB else (PAL['blue'] if q == thA else PAL['grey']) for q in range(6)]
    ins.bar(np.arange(1, 7), b, color=cols, edgecolor='k', linewidth=0.3, width=0.75)
    ins.set_ylim(0, 1.05); ins.set_xticks(range(1, 7)); ins.set_yticks([0, 1])
    ins.tick_params(labelsize=5.5, length=1.5, pad=1)
    ins.set_facecolor('white'); ins.grid(False)
    ins.set_title('Belief', fontsize=5.8, pad=1.5)
    ax.text(0.03, 0.03, TIT[j], transform=ax.transAxes, fontsize=6.3, ha='left', va='bottom', zorder=12,
            bbox=dict(boxstyle='square,pad=0.2', fc='white', ec='k', lw=0.4))
# legend for the map row, placed in the first map
hs = [Line2D([], [], color=PAL['blue'], lw=1.6, label='Track before switch'),
      Line2D([], [], color='k', lw=1.1, ls=(0, (2.5, 1.2)), label='Track after switch'),
      Line2D([], [], color=PAL['red'], lw=1.0, label='Patrol, model average'),
      Line2D([], [], color=PAL['orange'], lw=1.0, ls='--', label=r'Patrol, $\mathcal{M}_0$'),
      Line2D([], [], marker='*', color='k', ls='none', ms=7, label='Audit alarm')]
hs = hs + [Line2D([], [], marker=MarkerStyle(hull()), color=PAL['blue'], mec='k', mew=0.6, ls='none', ms=9, label='Vessel'),
           Line2D([], [], marker=MarkerStyle(hull()), color=PAL['red'], mec='k', mew=0.6, ls='none', ms=7.5, label='Patrol vessel')]
fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.52, 1.0), ncol=7, fontsize=6.5, handlelength=1.8,
           handletextpad=0.4, columnspacing=1.0, frameon=False)
# (e) beliefs and audit
ax = axs[1, 0]
for src, c, m, ls, l in SRC:
    ax.plot(hrs, f[src][:, thB], color=c, ls=ls, lw=1.3 if src == 'bJ' else 1.0, label=l)
ax.plot(hrs[1:], f['mu'], color='k', lw=0.9, label=r'$\mu_t$')
ax.axhline(MU, color=PAL['grey'], lw=0.8, ls=(0, (1, 1.2)))
ax.text(-5.6, MU + 0.04, 'Certified level', fontsize=6.0, color=PAL['grey'], ha='left')
ax.axvline(0, color='k', lw=0.7, ls=(0, (4, 2)))
ax.plot(t_al, f['mu'][k_al - 1], marker='*', ms=8, color='k', ls='none')
ax.set_xlabel('Time after switch (h)'); ax.set_ylabel('Belief in destination 6')
ax.set_ylim(-0.03, 1.55); ax.set_yticks([0, 0.5, 1.0]); ax.set_xlim(-6, hrs[-1] + 0.3)
ax.legend(loc='upper left', ncol=2, fontsize=6.2, handlelength=1.6, columnspacing=0.5)
# (f) patrol distance
ax = axs[1, 1]
hp = (np.arange(n + 1) - k0) / 3.0
for src, c, m, ls, l in SRC:
    ax.plot(hp, np.linalg.norm(P[src] - C[thB], axis=1), color=c, ls=ls, lw=1.3 if src == 'bJ' else 1.0, label=l)
ax.axhline(5, color=PAL['grey'], lw=0.8, ls=(0, (1, 1.2)))
ax.axvline(0, color='k', lw=0.7, ls=(0, (4, 2))); ax.axvline(t_al, color='k', lw=0.7, ls='-.')
w = hp >= -6
ymax = max(np.linalg.norm(P[src][w] - C[thB], axis=1).max() for src, *_ in SRC)
ax.set_xlim(-6, hp[-1] + 0.3); ax.set_ylim(0, ymax * 1.5)
ax.set_xlabel('Time after switch (h)'); ax.set_ylabel('Distance to destination 6 (km)')
ax.legend(loc='upper left', fontsize=6.2, handlelength=1.8)
# (g) evidence of each report
ax = axs[1, 2]
ell = f['llr']
cols = np.where(np.arange(1, n) >= nu, PAL['red'], PAL['blue'])
ax.bar(hrs[1:], ell, width=0.28, color=cols, edgecolor='k', linewidth=0.25)
ax.axhline(0, color='k', lw=0.6)
ax.axvline(0, color='k', lw=0.7, ls=(0, (4, 2))); ax.axvline(t_al, color='k', lw=0.7, ls='-.')
lo, hi = ell.min(), ell.max()
ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.6 * (hi - lo)); ax.set_xlim(-6, hrs[-1] + 0.3)
ax.set_xlabel('Time after switch (h)'); ax.set_ylabel(r'Evidence $\ell_t$ (nats)')
ax.legend(handles=[Patch(facecolor=PAL['blue'], edgecolor='k', lw=0.25, label='Before switch'),
                   Patch(facecolor=PAL['red'], edgecolor='k', lw=0.25, label='After switch')],
          loc='upper left', fontsize=6.2, handlelength=1.4)
# (h) patrol success on strongly misdirected switches
ax = axs[1, 3]
sp = PT['speeds']
for src, c, m, ls, l in SRC:
    ax.plot(sp, PT[('switch90', src)], color=c, marker=m, ls=ls, mfc='white', lw=1.3 if src == 'bJ' else 1.0, label=l)
ax.set_xlim(8, 42); ax.set_ylim(0, 1.0)
ax.set_xlabel('Patrol speed (kn)'); ax.set_ylabel('Patrol success')
ax.legend(loc='upper left', fontsize=6.2, handlelength=1.8)
label_panels(fig, axs, ['Approach', 'Course reversal', 'Audit alarm', 'Arrival', 'Beliefs and audit',
                        'Patrol distance', 'Evidence of each report', 'Patrol success over 129 switches'])
RC = save(fig, 'fig_ops', CHECK)
print(RC)
