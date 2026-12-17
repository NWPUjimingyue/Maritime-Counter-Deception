import numpy as np, pickle, time, torch, torch.nn as nn
from ais_models import CountModel, run_filters, det_stats, NO, NTH

torch.set_num_threads(1)
from paths import RES_AIS as RES
D = pickle.load(open(f'{RES}/ais_prep.pkl', 'rb'))
F = pickle.load(open(f'{RES}/ais_fit.pkl', 'rb'))
_, a1, a2, x1, x2 = F['best']
cm = CountModel(D['tr'], F['nz'], F['nb'], a1, a2, x1, x2)
RHO, RHOTH = 1e-3, 0.1
MINLEN = 12


def feats(t):
    return np.stack([t['x'] / 300, t['y'] / 300, t['sog'] / 30, np.sin(np.deg2rad(t['cog'])),
                     np.cos(np.deg2rad(t['cog']))], 1).astype(np.float32)


class GRUNet(nn.Module):
    def __init__(self, h=128, nout=NTH + NO):
        super().__init__()
        self.g = nn.GRU(5, h, batch_first=True)
        self.o = nn.Linear(h, nout)

    def forward(self, x):
        y, _ = self.g(x)
        return self.o(y)


def batches(seqs, ys, bs, rng):
    idx = rng.permutation(len(seqs))
    for k in range(0, len(idx), bs):
        sel = idx[k:k + bs]
        L = max(len(seqs[i]) for i in sel)
        X = np.zeros((len(sel), L, 5), np.float32)
        M = np.zeros((len(sel), L), np.float32)
        Y = [np.zeros((len(sel), L), np.int64) for _ in ys[0]]
        for j, i in enumerate(sel):
            n = len(seqs[i])
            X[j, :n] = seqs[i]
            M[j, :n] = 1
            for c in range(len(ys[0])):
                Y[c][j, :n] = ys[i][c]
        yield torch.tensor(X), torch.tensor(M), [torch.tensor(y) for y in Y]


def train_pred_gru(tracks, epochs=8, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = GRUNet()
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    seqs = [feats(t) for t in tracks]
    ys = [(np.full(len(t['o']), t['dest']), np.concatenate([t['o'][1:], [0]]),
           np.concatenate([np.ones(len(t['o']) - 1), [0]])) for t in tracks]
    for ep in range(epochs):
        for X, M, (yd, yo, mo) in batches(seqs, ys, 64, rng):
            out = net(X)
            ld = nn.functional.cross_entropy(out[..., :NTH].reshape(-1, NTH), yd.reshape(-1), reduction='none')
            lo = nn.functional.cross_entropy(out[..., NTH:].reshape(-1, NO), yo.reshape(-1), reduction='none')
            loss = ((ld * M.reshape(-1)).sum() + (lo * (M * mo.float()).reshape(-1)).sum()) / M.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def train_switch_gru(sw, plain, epochs=8, seed=0):
    """supervised switch detector: per-step label 1[k >= nu] on spliced training switches, 0 on plain tracks"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = GRUNet(nout=1)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    seqs = [feats(t) for t in sw] + [feats(t) for t in plain]
    ys = [((np.arange(len(t['o'])) >= t['nu']).astype(np.int64),) for t in sw] + \
         [(np.zeros(len(t['o']), np.int64),) for t in plain]
    for ep in range(epochs):
        for X, M, (y,) in batches(seqs, ys, 64, rng):
            out = net(X)[..., 0]
            l = nn.functional.binary_cross_entropy_with_logits(out, y.float(), reduction='none')
            loss = (l * M).sum() / M.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def gru_stats(net, t):
    with torch.no_grad():
        out = net(torch.tensor(feats(t))[None])[0].numpy()
    lpd = out[:, :NTH] - np.logaddexp.reduce(out[:, :NTH], axis=1, keepdims=True)
    pd = np.exp(lpd)
    lpo = out[:, NTH:] - np.logaddexp.reduce(out[:, NTH:], axis=1, keepdims=True)
    po = np.exp(lpo)
    n = len(t['o'])
    surp = np.array([-lpo[k - 1, t['o'][k]] for k in range(1, n)])
    ent = np.array([-(po[k - 1] * lpo[k - 1]).sum() for k in range(1, n)])
    w, es = 0.0, np.zeros(n - 1)
    for k in range(n - 1):
        w = max(0.0, w + surp[k] - ent[k]); es[k] = w
    # belief flip: drop of the belief in a previously most likely destination
    flip = np.zeros(n - 1)
    run_max = np.zeros(NTH)
    for k in range(1, n):
        run_max = np.maximum(run_max, pd[k - 1])
        flip[k - 1] = np.max(run_max - pd[k])
    return dict(gsurp=es, gflip=flip, pd=pd, nllg=surp)


def all_stats(tracks, gp, gs):
    S = []
    for t in tracks:
        f = run_filters(cm, t, RHO, RHOTH)
        s = det_stats(f)
        g = gru_stats(gp, t)
        s['gsurp'], s['gflip'] = g['gsurp'], g['gflip']
        with torch.no_grad():
            s['gsw'] = torch.sigmoid(gs(torch.tensor(feats(t))[None])[0, 1:, 0]).numpy()
        s['_f'] = dict(b0=f['b0'], b1=f['b1'], bJ=f['bJ'], mu=f['mu'], llr=f['llr'], nll0=f['nll0'],
                       nll1=f['nll1'], nllJ=f['nllJ'], pd=g['pd'], nllg=g['nllg'])
        S.append(s)
    return S


DETS = ['meta', 'cusum', 'typ', 'surp', 'gsurp', 'gflip', 'gsw']


def runmax(x):
    return np.maximum.accumulate(x)


def evaluate(S_plain, S_sw, sw, det, thr):
    fa = np.mean([s[det].max() >= thr for s in S_plain])
    hits, delays, cens = [], [], []
    for s, t in zip(S_sw, sw):
        st = s[det]
        idx = np.flatnonzero(st >= thr)
        k = idx[0] + 1 if idx.size else None        # alarm after observation k
        n = len(st)
        if k is not None and k >= t['nu']:
            hits.append(1); delays.append(k - t['nu'] + 1); cens.append(k - t['nu'] + 1)
        else:
            hits.append(0); cens.append(n - t['nu'] + 1)
    return fa, np.array(hits), np.array(delays), np.array(cens)


if __name__ == '__main__':
    t0 = time.time()
    tr = D['tr']
    va = [t for t in D['va'] if len(t['o']) >= MINLEN]
    te = [t for t in D['te'] if len(t['o']) >= MINLEN]
    gp = train_pred_gru(tr)
    print('pred gru %.0fs' % (time.time() - t0), sum(p.numel() for p in gp.parameters()), flush=True)
    rng = np.random.default_rng(5)
    plain_tr = [tr[i] for i in rng.choice(len(tr), 6000, replace=False)]
    gs = train_switch_gru(D['sw_tr'], plain_tr)
    print('switch gru %.0fs' % (time.time() - t0), flush=True)
    Sva, Sswva = all_stats(va, gp, gs), all_stats(D['sw_va'], gp, gs)
    Ste, Sswte = all_stats(te, gp, gs), all_stats(D['sw_te'], gp, gs)
    print('stats %.0fs' % (time.time() - t0), flush=True)
    pickle.dump(dict(Sva=Sva, Sswva=Sswva, Ste=Ste, Sswte=Sswte, sw_va=D['sw_va'], sw_te=D['sw_te'],
                     va=va, te=te, nparams=sum(p.numel() for p in gp.parameters())),
                open(f'{RES}/ais_stats.pkl', 'wb'))
    torch.save(gp.state_dict(), f'{RES}/gru_pred.pt')
    torch.save(gs.state_dict(), f'{RES}/gru_switch.pt')
    print('saved')
