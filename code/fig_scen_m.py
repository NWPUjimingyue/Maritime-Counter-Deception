import numpy as np
from figstyle_m import *
from eng import Params
from runner import make_observer, make_fleet
from agents import run_episode
from kin_m import run_episode_kin, KIN
from cfg import SEL
from matplotlib.lines import Line2D
import matplotlib.patches as mp

# Methods:
# 1. Scenario A: one episode of the level-2 deceiver F2 against O1-FE with true zone 2 (first seed with a
#    reveal and at least two spoofing offsets); fleet bin, observations, spoofing offsets and inspection flights.
# 2. Scenario B: one kinematic episode of F2 against O1-FE, plan view of all vessel tracks, reported AIS
#    positions, observation bins, radar horizon and start of the interdiction window.
P = Params('A')
r = None
for seed in range(60):
    rng = np.random.default_rng(seed)
    obs = make_observer(P, SEL['R1-FE']); fleet = make_fleet(P, ('B2',))
    rr = run_episode(P, obs, fleet, 1, rng)
    if rr['nu'] is not None and sum(rr['ds'] != 0) >= 2:
        r = rr; break
fig, axs = grid_fig(1, 2, h_panel=2.15, wspace=0.22, left=0.07, right=0.985)
# (a)
ax = axs[0, 0]
T = P.T; t = np.arange(T + 1)
for xb in P.xs:
    ax.axhline(xb, color='k', lw=0.7, ls=(0, (3, 2)))
ax.axvline(T - P.E + 0.5, color='k', lw=0.6, ls=':')
ax.plot(t, r['xs'], '-', color=PAL['blue'], marker='o', ms=3.6, mfc='white', lw=1.2, label='Fleet bin $x_t$')
ax.plot(t[1:], r['os'][1:], ls='none', marker='x', color='k', ms=4.5, mew=0.9, label='Observation $o_t$')
k_d = [k for k in range(T) if r['ds'][k] != 0 and r['rs'][k] == 0]
ax.quiver([k + 1 for k in k_d], [r['xs'][k + 1] for k in k_d], [0] * len(k_d), [r['ds'][k] for k in k_d],
          angles='xy', scale_units='xy', scale=1.2, color=PAL['orange'], width=0.006, headwidth=4, label='Spoofing $d_t$')
k_r = [k for k in range(T) if r['rs'][k] == 1]
ax.plot([k + 1 for k in k_r], [-0.45] * len(k_r), ls='none', marker='^', color=PAL['red'], ms=5, clip_on=False,
        label='Inspection flight')
ax.set_xlim(-0.3, T + 0.3); ax.set_ylim(-0.8, P.X + 1.2)
ax.set_xticks(range(0, T + 1, 2)); ax.set_yticks(range(0, P.X))
ax.set_xlabel('Epoch $t$'); ax.set_ylabel('Lateral bin')
h, l = ax.get_legend_handles_labels()
h.append(Line2D([], [], color='k', lw=0.7, ls=(0, (3, 2)))); l.append('Zone bin')
h.append(Line2D([], [], color='k', lw=0.6, ls=':')); l.append('Window start')
ax.legend(h, l, loc='upper left', ncol=3, handlelength=1.6, columnspacing=0.5)
# (b)
ax = axs[0, 1]
rec = []
rng = np.random.default_rng(12)
rk = run_episode_kin(P, make_observer(P, SEL['R1-FE']), make_fleet(P, ('B2',)), 1, rng, rec=rec)
pos = np.array([p for p in rec if not isinstance(p, tuple)])
obs = [p for p in rec if isinstance(p, tuple)]
Na = P.Na
for i in range(pos.shape[1]):
    ax.plot(pos[:, i, 0], pos[:, i, 1], color=PAL['blue'] if i < Na else PAL['purple'], lw=0.8,
            ls='-' if i < Na else (0, (2.5, 1.2)))
bk, R0 = KIN['bin_km'], KIN['R0']
for (_, k, o, rr_, d, sp) in obs:
    Rk = R0 * (1 - k / (P.T + 1))
    ax.plot((o - 4) * bk, Rk, marker='x', color='k', ms=4.5, mew=0.9, ls='none')
    if sp != 0:
        lat = pos[min(int(k * 30), len(pos) - 1), :Na, 0].mean() + sp
        ax.plot(lat, Rk, marker='D', color=PAL['orange'], mfc='white', ms=3.6, ls='none')
for xb in P.xs:
    ax.add_patch(mp.Wedge(((xb - 4) * bk, 0), 6.5, 0, 180, facecolor='none', edgecolor='k', lw=0.7, hatch='////'))
ax.axhline(KIN['Rh'], color='k', lw=0.6, ls='--')
ax.axhline(R0 * P.E / (P.T + 1), color='k', lw=0.6, ls=':')
ax.set_xlim(-22, 22); ax.set_ylim(-2, 104)
ax.set_xlabel('Lateral position (km)'); ax.set_ylabel('Distance to coast (km)')
hs = [Line2D([], [], color=PAL['blue'], lw=0.9), Line2D([], [], color=PAL['purple'], lw=0.9, ls=(0, (2.5, 1.2))),
      Line2D([], [], marker='D', color=PAL['orange'], mfc='white', ls='none', ms=3.6),
      Line2D([], [], marker='x', color='k', ls='none', ms=4.5), Line2D([], [], color='k', lw=0.6, ls='--'),
      Line2D([], [], color='k', lw=0.6, ls=':'), mp.Patch(facecolor='none', edgecolor='k', hatch='////', lw=0.7)]
ax.legend(hs, ['Fishing vessel', 'Support vessel', 'Spoofed AIS position', 'Observation bin', 'Radar horizon',
               'Interdiction window', 'Protected zone'], loc='upper right', handlelength=1.8)
label_panels(fig, axs, ['Scenario A episode', 'Scenario B plan view'])
RC = save(fig, 'fig_scenarios', CHECK)
print('nu', r['nu'], 'ds', r['ds'], 'xs', r['xs'], 'kin ir', rk['ir'], RC)
