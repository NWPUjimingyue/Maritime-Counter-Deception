"""AIS (DMA Kattegat 2019, TrAISformer release): resampling, grid, observations, destinations,
spliced intent switches with known change points."""
import numpy as np, pickle
from scipy.cluster.vq import kmeans2

from paths import AIS_DATA as SRC, RES_AIS
OUT = RES_AIS + '/ais_prep.pkl'
LAT0, LAT1, LON0, LON1, SMAX = 55.5, 58.0, 10.3, 13.0, 30.0
KM_LAT = 111.2
KM_LON = 111.2 * np.cos(np.deg2rad(56.75))
CELL, BLOCK = 5.0, 15.0
NSEC, NSPD = 16, 3


def load(split):
    d = pickle.load(open(f'{SRC}/ct_dma_{split}.pkl', 'rb'))
    tracks = []
    for e in d:
        a = e['traj'][::2]          # 10 min -> 20 min
        lat = LAT0 + a[:, 0] * (LAT1 - LAT0)
        lon = LON0 + a[:, 1] * (LON1 - LON0)
        y = (lat - LAT0) * KM_LAT
        x = (lon - LON0) * KM_LON
        sog = a[:, 2] * SMAX
        cog = (a[:, 3] * 360.0) % 360.0
        tracks.append(dict(mmsi=int(e['mmsi']), x=x, y=y, sog=sog, cog=cog, ts=a[:, 4]))
    return tracks


def obs_of(sog, cog):
    sec = np.floor(((cog + 360.0 / NSEC / 2) % 360) / (360.0 / NSEC)).astype(int) % NSEC
    spd = np.where(sog < 3, 0, np.where(sog < 12, 1, 2))
    return sec * NSPD + spd


def grid(x, y):
    nx = int(np.ceil((LON1 - LON0) * KM_LON / CELL))
    cx = np.clip((x // CELL).astype(int), 0, nx - 1)
    cy = np.clip((y // CELL).astype(int), 0, int(np.ceil((LAT1 - LAT0) * KM_LAT / CELL)) - 1)
    return cy * nx + cx


def block(x, y):
    nx = int(np.ceil((LON1 - LON0) * KM_LON / BLOCK))
    cx = np.clip((x // BLOCK).astype(int), 0, nx - 1)
    cy = np.clip((y // BLOCK).astype(int), 0, int(np.ceil((LAT1 - LAT0) * KM_LAT / BLOCK)) - 1)
    return cy * nx + cx


def prep():
    tr, va, te = load('train'), load('valid'), load('test')
    ends = np.array([[t['x'][-1], t['y'][-1]] for t in tr])
    np.random.seed(3)
    best = None
    for rep in range(10):
        c, lab = kmeans2(ends, 6, minit='++', seed=rep)
        inert = ((ends - c[lab]) ** 2).sum()
        if best is None or inert < best[0]:
            best = (inert, c, lab)
    C = best[1]
    # order clusters by latitude for stable labels G1..G6 (north to south)
    order = np.argsort(-C[:, 1])
    C = C[order]
    for sp in (tr, va, te):
        for t in sp:
            t['o'] = obs_of(t['sog'], t['cog'])
            t['z'] = grid(t['x'], t['y'])
            t['blk'] = block(t['x'], t['y'])
            t['dest'] = int(np.argmin(((C - [t['x'][-1], t['y'][-1]]) ** 2).sum(1)))
    return tr, va, te, C


def bearing(dx, dy):
    return np.rad2deg(np.arctan2(dx, dy)) % 360.0


def angdiff(a, b):
    d = np.abs((a - b) % 360.0)
    return np.minimum(d, 360.0 - d)


def splice(tracks, C, n_target=1000, seed=0, max_pairs=400000):
    """join prefix of voyage A (dest thA) with suffix of voyage B (dest thB != thA) at a common cell"""
    rng = np.random.default_rng(seed)
    idx_by_cell = {}
    for i, t in enumerate(tracks):
        for k in range(len(t['z'])):
            idx_by_cell.setdefault(int(t['z'][k]), []).append((i, k))
    out = []
    tried = 0
    order = rng.permutation(len(tracks))
    while len(out) < n_target and tried < max_pairs:
        i = int(order[tried % len(order)])
        tried += 1
        A = tracks[i]
        n = len(A['z'])
        if n < 10:
            continue
        ka = int(rng.integers(4, n - 3))          # at least 4 prefix steps (80 min)
        cands = idx_by_cell.get(int(A['z'][ka]), [])
        if not cands:
            continue
        j, kb = cands[int(rng.integers(len(cands)))]
        B = tracks[j]
        if j == i or B['dest'] == A['dest'] or len(B['z']) - kb < 4:
            continue
        if angdiff(A['cog'][ka], B['cog'][kb]) > 30 or abs(A['sog'][ka] - B['sog'][kb]) > 2:
            continue
        # departure from the original continuation of at least 10 km within 2 h (6 steps)
        m = min(6, n - ka - 1, len(B['z']) - kb - 1)
        if m < 3:
            continue
        dxa = A['x'][ka + 1:ka + 1 + m] - A['x'][ka]
        dya = A['y'][ka + 1:ka + 1 + m] - A['y'][ka]
        dxb = B['x'][kb + 1:kb + 1 + m] - B['x'][kb]
        dyb = B['y'][kb + 1:kb + 1 + m] - B['y'][kb]
        if np.max(np.hypot(dxa - dxb, dya - dyb)) < 10:
            continue
        L = min(ka + 1 + (len(B['z']) - kb - 1), 72)
        def cat(key):
            return np.concatenate([A[key][:ka + 1], B[key][kb + 1:]])[:L]
        s = dict(x=cat('x'), y=cat('y'), sog=cat('sog'), cog=cat('cog'), o=cat('o'), z=cat('z'), blk=cat('blk'),
                 nu=ka + 1, thA=A['dest'], thB=B['dest'], src=(i, j))
        # geometric misdirection (independent of all detectors): angle between the course over the last
        # 2 h of the prefix and the bearing from the switch point to the new destination
        k0 = max(ka - 6, 0)
        crs = bearing(A['x'][ka] - A['x'][k0], A['y'][ka] - A['y'][k0])
        brg = bearing(C[B['dest'], 0] - A['x'][ka], C[B['dest'], 1] - A['y'][ka])
        s['geo'] = float(angdiff(crs, brg))
        out.append(s)
    return out


if __name__ == '__main__':
    tr, va, te, C = prep()
    sw_va = splice(va, C, 1000, seed=1)
    sw_te = splice(te, C, 1000, seed=2)
    sw_tr = splice(tr, C, 6000, seed=3)
    for sp in (tr, va, te):
        for t in sp:
            for k in ('x', 'y', 'sog', 'cog', 'o', 'z', 'blk'):
                t[k] = t[k][:72]
    pickle.dump(dict(tr=tr, va=va, te=te, C=C, sw_va=sw_va, sw_te=sw_te, sw_tr=sw_tr), open(OUT, 'wb'))
    print(len(tr), len(va), len(te), 'switches', len(sw_va), len(sw_te), len(sw_tr))
    print('dest counts', np.bincount([t['dest'] for t in tr]))
    print('median prefix/suffix h', np.median([s['nu'] for s in sw_te]) / 3,
          np.median([len(s['o']) - s['nu'] for s in sw_te]) / 3)
    print('geo quantiles', np.percentile([s['geo'] for s in sw_te], [10, 25, 50, 75, 90]))
