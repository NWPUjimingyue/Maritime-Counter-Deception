"""Patrol positioning on real AIS tracks: a patrol vessel starts at the centroid of the six destinations and
every 20 min heads at constant speed for the destination with the highest belief (destination model M0, model
average of the two-level model, GRU destination belief). Success: within 5 km of the true destination when
the voyage ends (the new destination for a spliced switch)."""
import pickle, numpy as np
from paths import RES_AIS as RES
A = pickle.load(open(f'{RES}/ais_stats.pkl', 'rb'))
D = pickle.load(open(f'{RES}/ais_prep.pkl', 'rb'))
F = pickle.load(open(f'{RES}/ais_final.pkl', 'rb'))
C = D['C']
SPEEDS = [10, 15, 20, 25, 30, 35, 40]


def patrol(bel, dest, speed_kn, start, r=5.0):
    step = speed_kn * 1.852 / 3.0
    p = start.copy()
    for k in range(len(bel)):
        g = C[np.argmax(bel[k])]
        d = g - p
        n = np.linalg.norm(d)
        p = g.copy() if n <= step else p + d / n * step
    return np.linalg.norm(p - C[dest]) <= r


if __name__ == '__main__':
    start = C.mean(0)
    geo = np.asarray(F['geo'])
    out = dict(speeds=SPEEDS)
    sets = {'switch': (A['Sswte'], A['sw_te'], 'thB', np.ones(len(geo), bool)),
            'switch90': (A['Sswte'], A['sw_te'], 'thB', geo > 90),
            'plain': (A['Ste'], A['te'], 'dest', np.ones(len(A['te']), bool))}
    for name, (S, T, kd, m) in sets.items():
        for src in ('b0', 'bJ', 'pd'):
            out[(name, src)] = np.array([np.mean([patrol(s['_f'][src], t[kd], v, start)
                                                  for s, t, mm in zip(S, T, m) if mm]) for v in SPEEDS])
            print(name, src, int(m.sum()), np.round(out[(name, src)], 3), flush=True)
    pickle.dump(out, open(f'{RES}/ais_patrol.pkl', 'wb'))
