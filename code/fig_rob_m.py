import pickle, numpy as np, os
from figstyle_m import *
from analysis import store, table, cell, summary, CLASSES, RES
from cfg import SEL, ORDER, BSPEC

# Methods:
# 1. (a) violation probability against F2 for fleets of 3, 6 and 9 vessels (stores N and mainA, 300 episodes).
# 2. (b) worst-case interdiction rate against F0, DPP and F2 of MARL versus self-play episodes (marlcurve,
#    200 episodes per cell) and of three observers without training (main store).
# 3. (c) dot plot of the worst-case interdiction rate over F0, DPP, F2, MARL-F and F2-Q under 1.5 times the far-range noise,
#    twice the spoofing budget and a less disciplined honest fleet (gamma_0 = 0.75), without retuning (store shift).
# 4. (d) dumbbell plot of the class mean of the interdiction rate over F0, DPP, F2, F2-WB, MARL-F and F2-Q in the discrete Scenario A
#    and the kinematic Scenario B (kin_A.pkl, 300 episodes per cell).
SA = store('mainA'); SN = store('N'); SS = store('shift')
fig, axs = grid_fig(2, 2, h_panel=1.95, wspace=0.36, hspace=0.55, left=0.075)
SHOW = ['aleph', 'MARL', 'Hedge', 'Late', 'R1-FE', 'R2-Mix', 'R2-FE', 'R2-FE-C', 'R2-FE-CA']
# (a)
ax = axs[0, 0]
NN = (3, 6, 9)
VA = {}
for d in SHOW:
    y = []
    for N in NN:
        if N == 6:
            c = cell(SA, 'A', d, 'B2')
        else:
            s = SEL[d] if d != 'MARL' else ('MARL', (('N', N),))
            c = cell(SN, 'A', s, None, N=N, bspec=('B2',))
        y.append(c['pk'] if c is not None else np.nan)
    VA[d] = y
    c_, m, ls, l = OBS[d]
    ax.plot(NN, y, color=c_, marker=m, ls=ls, mfc='white' if 'FE' not in d else c_, lw=1.3 if 'FE' in d else 0.9)
ax.set_xticks(NN); ax.set_xlim(2.6, 9.4); ax.set_ylim(0, 1.32); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel('Fleet size $N$'); ax.set_ylabel('Violation probability against F2')
print('viol vs N', {d: np.round(v, 3) for d, v in VA.items()})
# (b)
ax = axs[0, 1]
MC_ = pickle.load(open(f'{RES}/marlcurve_A.pkl', 'rb'))
eps = (1000, 3000, 10000, 30000, 100000, 300000, 1000000)
wc = []
for e in eps:
    v = []
    for b in ('B0', 'DPP', 'B2'):
        k = [kk for kk in MC_ if kk[3] == str(('MARL', (('episodes', e),))) and kk[4] == str((b,))][0]
        v.append(np.mean([r['ir'] for r in MC_[k]['res']]))
    wc.append(min(v))
c_, m, ls, l = OBS['MARL']
ax.plot(eps, wc, color=c_, marker=m, ls='-', label='MARL (trained)')
for d in ('R2-FE-CA', 'R2-FE-C', 'R1-FE', 'Late'):
    v = min(cell(SA, 'A', d, b)['ir'] for b in ('B0', 'DPP', 'B2'))
    c_, m, ls, l = OBS[d]
    ax.axhline(v, color=c_, ls=ls, lw=1.1, label=l + ' (no training)')
ax.set_xscale('log'); ax.set_xlim(7e2, 1.5e6); ax.set_ylim(0.3, 1.05)
ax.set_xlabel('Self-play episodes'); ax.set_ylabel('Worst-case interdiction rate')
ax.legend(loc='lower right', handlelength=2.0)
print('marl curve', dict(zip(eps, np.round(wc, 3))))
# (c)
ax = axs[1, 0]
DS = ['aleph', 'MARL', 'Late', 'R1-FE', 'R2-Mix', 'R2-FE', 'R2-FE-C', 'R2-FE-CA']
shifts = {'Noise': {'w_sf': 2.25}, 'Spoofing budget': {'w_Nd2': 1}, 'Doctrine': {'w_beta': 0.75}}
SH = {}
for sn, kw in shifts.items():
    vals = []
    for d in DS:
        v = [cell(SS, 'A', d, b, pkw=kw) for b in ('B0', 'DPP', 'B2', 'MARL-B', 'Q')]
        vals.append(min(c['ir'] for c in v if c is not None))
    SH[sn] = vals
dot_rows(ax, [OBS[d][3] for d in DS], [SH[k] for k in shifts],
         [(PAL['blue'], 'o', True, 'Noise'), (PAL['orange'], 's', False, 'Spoofing budget'),
          (PAL['black'], '^', False, 'Doctrine')], 'Worst-case interdiction rate', xlim=(0.44, 0.82))
ax.legend(loc='lower left', handlelength=1.2)
print('shift', {k: dict(zip(DS, np.round(v, 3))) for k, v in SH.items()})
# (d)
ax = axs[1, 1]
K = pickle.load(open(f'{RES}/kin_A.pkl', 'rb'))
B6 = ['B0', 'DPP', 'B2', 'B2-MA', 'MARL-B', 'Q']
CL = {'honest': ['B0'], 'feint': ['DPP', 'B2', 'B2-MA'], 'ambiguity': ['Q'], 'learned': ['MARL-B']}
DS2 = ['R1', 'aleph', 'MARL', 'Late', 'R1-FE', 'R2-Mix', 'R2-FE', 'R2-FE-C', 'R2-FE-CA']
ca, ck, worstc, pkc = [], [], [], []
for d in DS2:
    va = {b: cell(SA, 'A', d, b)['ir'] for b in B6}
    vk = {b: np.mean([r['ir_eff'] for r in K[(d, b)]]) for b in B6}
    ca.append(np.mean([np.mean([va[b] for b in bs]) for bs in CL.values()]))
    ck.append(np.mean([np.mean([vk[b] for b in bs]) for bs in CL.values()]))
    worstc.append(min(vk.values())); pkc.append(np.mean([r['pk'] for r in K[(d, 'B2')]]))
dot_rows(ax, [OBS[d][3] for d in DS2], [ca, ck],
         [(PAL['black'], 'o', False, 'Scenario A (discrete)'), (PAL['red'], 'o', True, 'Scenario B (kinematic)')],
         'Class-mean interdiction rate', xlim=(0.52, 0.84))
ax.legend(loc='lower left', handlelength=1.2)
print('kin', {d: (round(a, 3), round(c, 3), round(w, 3), round(p, 3)) for d, a, c, w, p in zip(DS2, ca, ck, worstc, pkc)})
from matplotlib.lines import Line2D
hs = [Line2D([], [], color=OBS[d][0], ls=OBS[d][2], marker=OBS[d][1], mfc='white' if 'FE' not in d else OBS[d][0],
             ms=3.8, lw=1.3 if 'FE' in d else 0.9) for d in SHOW]
axs[0, 0].legend(hs, [OBS[d][3] for d in SHOW], loc='upper left', ncol=2, handlelength=2.0, columnspacing=0.6)
label_panels(fig, axs, ['Fleet size', 'Training cost of MARL', 'Shifted operating conditions', 'Discrete versus kinematic game'])
RC = save(fig, 'fig_robustness', CHECK)
print(RC)
