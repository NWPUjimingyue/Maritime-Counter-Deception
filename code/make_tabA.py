from paths import TAB_DIR
"""Rows of the main comparison table (maritime scenario)."""
import pickle, os, numpy as np
from analysis import store, table, summary, CLASSES, RES
from cfg import ORDER
st = store('mainA')
B = ['B0', 'DPP', 'MARL-B', 'B1', 'B2', 'B2-A', 'B2-MA', 'Q']
T = table(st, 'A', ORDER, B)
BR = {}
for d in ORDER:
    f = f'{RES}/br_{d}.pkl'
    if os.path.exists(f):
        BR[d] = pickle.load(open(f, 'rb'))['ir']
NAME = {'R0': r'\Ok{0} (no theory of mind)', 'IPOMDP': 'I-POMDP ($k{=}1$)', 'SPRT': 'SPRT', 'aleph': r'$\aleph$-IPOMDP',
        'MARL': 'MARL self-play', 'Hedge': 'Even split', 'Late': 'Late commit ($t_c{=}9$)', 'R1': r'\Ok{1} ($k{=}1$)',
        'R1-M1': r'\Ok{1}\MO{} (signature only)', 'R2': r'\Ok{2} ($k{=}2$)', 'R2-Mix': r'\Ok{2}-Mix (mixed prior)',
        'R1-FE': r'\Ok{1}\FE', 'R2-FE': r'\Ok{2}\FE', 'R2-FE-C': r'\Ok{2}\FE\textsf{-CC}', 'R2-FE-CA': r'\Ok{2}\FE\textsf{-CCA}'}
rows = {}
for d in ORDER:
    v = [T[(d, b)]['ir'] if (d, b) in T else np.nan for b in B]
    br = BR[d].mean() if d in BR else np.nan
    sm = summary(T, d, B)
    worst = np.nanmin(v + [br])
    rows[d] = v + [br, sm['cmean'], worst, T[(d, 'B2')]['pk']]
M = np.array([rows[d] for d in ORDER])


def fmt(col, j):
    x = M[:, j]
    ok = ~np.isnan(x)
    order = np.argsort(-x if j != M.shape[1] - 1 else x)
    order = [i for i in order if ok[i]]
    best, second = (order[0], order[1]) if len(order) > 1 else (-1, -1)
    out = []
    for i in range(len(ORDER)):
        s = '--' if np.isnan(x[i]) else '%.3f' % x[i]
        if i == best: s = r'\textbf{%s}' % s
        elif i == second: s = r'\underline{%s}' % s
        out.append(s)
    return out


cols = [fmt(None, j) for j in range(M.shape[1])]
lines = [NAME[d] + ' & ' + ' & '.join(cols[j][i] for j in range(M.shape[1])) + r' \\' for i, d in enumerate(ORDER)]
open(TAB_DIR + '/tab_main_A_rows.tex', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
hw = max(T[k]['hw'] for k in T)
print('max half-width %.3f' % hw)
