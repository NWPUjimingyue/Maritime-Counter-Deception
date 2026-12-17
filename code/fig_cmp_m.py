import pickle, numpy as np, os
from figstyle_m import *
from analysis import store, table, cell, RES
from cfg import SEL, ORDER, BSPEC
from matplotlib.lines import Line2D

# Methods:
# 1. Scenario A test episodes (main store): 500 episodes per cell against F0, DPP and MARL-F, 300 against the
#    planned deceivers; 48 open-loop cover courses (cover course store, 60 episodes each); best-response fleets
#    (br_<observer>.pkl, 300 episodes each); commitment-check variants (chk store).
# 2. (a) expected interdiction rate against a mixture of F0 and F2 versus the probability of a deceptive approach.
# 3. (b) interdiction rate against F0 versus violation probability against F2.
# 4. (c) dot plot of the worst-case interdiction rate over the eight fleet policies, over the 48 cover courses and against
#    the best response to each observer.
# 5. (d) interdiction rate of O2-FE (dot plot) without check, with the break-even hedge only, with the flight reserve only,
#    with the full commitment check, with the allocation maximising the expected interdiction probability plus the flight
#    reserve, and with the full check plus audit agreement (O2-FE-CCA).
st = store('mainA')
B8 = ['B0', 'DPP', 'MARL-B', 'B1', 'B2', 'B2-A', 'B2-MA', 'Q']
T = table(st, 'A', ORDER, B8)
SHOW = ['R1', 'R2', 'aleph', 'MARL', 'Hedge', 'Late', 'R1-FE', 'R2-Mix', 'R2-FE', 'R2-FE-C', 'R2-FE-CA']
fig, axs = grid_fig(2, 2, h_panel=1.95, wspace=0.30, hspace=0.55, left=0.075, top=0.905)
# (a)
ax = axs[0, 0]
pi = np.linspace(0, 1, 51)
for d in SHOW:
    c, m, ls, l = OBS[d]
    y = (1 - pi) * T[(d, 'B0')]['ir'] + pi * T[(d, 'B2')]['ir']
    ax.plot(pi, y, color=c, ls=ls, marker=m, markevery=10, ms=3.3, mfc='white', lw=1.3 if 'FE' in d else 0.9)
ax.set_xlabel('Probability of a deceptive approach'); ax.set_ylabel('Expected interdiction rate')
ax.set_xlim(-0.02, 1.02); ax.set_ylim(0.3, 0.95)
axi = ax.inset_axes([0.15, 0.13, 0.42, 0.36])
for d in ['MARL', 'Late', 'R1-FE', 'R2-Mix', 'R2-FE', 'R2-FE-C', 'R2-FE-CA']:
    c, m, ls, l = OBS[d]
    y = (1 - pi) * T[(d, 'B0')]['ir'] + pi * T[(d, 'B2')]['ir']
    axi.plot(pi, y, color=c, ls=ls, marker=m, markevery=10, ms=2.6, mfc='white', lw=1.1 if 'FE' in d else 0.8)
axi.set_xlim(-0.02, 1.02); axi.set_ylim(0.74, 0.87)
axi.set_xticks([0, 0.5, 1]); axi.set_yticks([0.8, 0.85])
axi.tick_params(labelsize=7, length=2, pad=1)
axi.set_facecolor('white')
# (b)
ax = axs[0, 1]
for d in SHOW:
    c, m, ls, l = OBS[d]
    ax.plot(T[(d, 'B0')]['ir'], T[(d, 'B2')]['pk'], marker=m, color=c, ms=5.5, mfc='white' if 'FE' not in d else c,
            mec=c, ls='none', mew=1.0)
axj = ax.inset_axes([0.30, 0.55, 0.40, 0.40])
for d in SHOW:
    c, m, ls, l = OBS[d]
    if T[(d, 'B0')]['ir'] > 0.82 and T[(d, 'B2')]['pk'] < 0.3:
        axj.plot(T[(d, 'B0')]['ir'], T[(d, 'B2')]['pk'], marker=m, color=c, ms=5.0, mfc='white' if 'FE' not in d else c,
                 mec=c, ls='none', mew=1.0)
axj.set_xlim(0.826, 0.852); axj.set_ylim(0.09, 0.23)
axj.set_xticks([0.83, 0.84, 0.85]); axj.set_yticks([0.1, 0.15, 0.2])
axj.tick_params(labelsize=7, length=2, pad=1)
ax.set_xlabel('Interdiction rate against F0'); ax.set_ylabel('Violation probability against F2')
ax.set_xlim(0.58, 0.9); ax.set_ylim(-0.03, 1.0)
# (c)
ax = axs[1, 0]
F = store('feint')
fam = [('feint', (('delay', a), ('depth', b), ('dec_feint', c), ('dec_reveal', d), ('dec_late', e)))
       for a in (0, 1, 2) for b in (0.5, 1.0) for c in (0, 1) for d in (0, 1) for e in (0, 1)]
DS = ['aleph', 'MARL', 'Hedge', 'Late', 'R1-FE', 'R2-Mix', 'R2-FE', 'R2-FE-C', 'R2-FE-CA']
w8, wf, wb = [], [], []
for d in DS:
    w8.append(min(T[(d, b)]['ir'] for b in B8))
    v = [cell(F, 'A', d, None, bspec=f) for f in fam]
    wf.append(min(c['ir'] for c in v if c is not None))
    f = f'{RES}/br_{d}.pkl'
    wb.append(pickle.load(open(f, 'rb'))['ir'].mean() if os.path.exists(f) else np.nan)
dot_rows(ax, [OBS[d][3] for d in DS], [w8, wf, wb],
         [(PAL['blue'], 'o', True, 'Eight policies'), (PAL['orange'], 's', False, '48 cover courses'),
          (PAL['black'], 'x', True, 'Best response')], 'Worst-case interdiction rate', xlim=(0.24, 0.9))
ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
ax.legend(loc='upper left', handlelength=1.0, borderaxespad=0.3)
print('worst8', dict(zip(DS, np.round(w8, 3)))); print('cover', dict(zip(DS, np.round(wf, 3)))); print('BR', dict(zip(DS, np.round(wb, 3))))
# (d)
ax = axs[1, 1]
C = store('chk')
nm, kw = SEL['R2-FE']
var = [('R2-FE', None, 'No check'), ('H', (nm, kw + (('chk', 'H'),)), 'Break-even only'),
       ('S', (nm, kw + (('chk', 'S'),)), 'Flight reserve only'), ('R2-FE-C', None, 'Full check'),
       ('EC', (nm, kw + (('chk', 'EC'),)), 'Interdiction allocation'), ('R2-FE-CA', None, 'Check and agreement')]
opp = ['B0', 'DPP', 'B2', 'Q', 'MARL-B']
sty = [(PAL['grey'], 'o', False), (PAL['gold'], '^', False), (PAL['blue'], 's', False), (PAL['navy'], 'p', True),
       (PAL['purple'], 'D', False), (PAL['red'], 'H', True)]
CH = {}
off = np.linspace(-0.3, 0.3, 6)
for i, (k, spec, lab) in enumerate(var):
    yv = []
    for b in opp:
        cc = cell(C, 'A', spec, b) if spec is not None else cell(st, 'A', k, b)
        yv.append(cc['ir'] if cc is not None else np.nan)
    CH[lab] = yv
    c, m, filled = sty[i]
    ax.plot(np.arange(len(opp)) + off[i], yv, ls='none', marker=m, color=c, mec=c, mfc=c if filled else 'white',
            ms=4.0, mew=0.9, label=lab)
for j in range(len(opp) - 1):
    ax.axvline(j + 0.5, color='0.6', lw=0.5, ls=':')
ax.set_xticks(np.arange(len(opp))); ax.set_xticklabels([FLT[b][2] for b in opp])
ax.set_xlim(-0.5, len(opp) - 0.5); ax.set_ylim(0.50, 0.92)
ax.set_xlabel('Fleet policy'); ax.set_ylabel('Interdiction rate of O2-FE')
ax.grid(axis='x', visible=False)
ax.legend(loc='lower left', ncol=2, handlelength=1.0, columnspacing=0.5, fontsize=7)
print('chk', {k: np.round(v, 3) for k, v in CH.items()})
hs = [Line2D([], [], color=OBS[d][0], ls=OBS[d][2], marker=OBS[d][1], mfc='white' if 'FE' not in d else OBS[d][0],
             ms=3.8, lw=1.3 if 'FE' in d else 0.9) for d in SHOW]
fig.legend(hs, [OBS[d][3] for d in SHOW], loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=6, handlelength=2.0,
           columnspacing=0.8)
label_panels(fig, axs, ['Mixture of honest and deceptive fleets', 'Honest performance versus violation', 'Worst-case interdiction', 'Elements of the commitment check'])
RC = save(fig, 'fig_compare', CHECK)
print(RC)
