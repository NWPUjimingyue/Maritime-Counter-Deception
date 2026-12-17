"""Accumulating result stores: run only the cells that are missing."""
import pickle, os
from runner import run, RES


def key_of(t):
    scen, N, pkw, rs, bs = t[:5]
    return (scen, N, tuple(sorted(pkw.items())), str(rs), str(bs))


def load(name, seed_from=()):
    f = f'{RES}/store_{name}.pkl'
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    st = {}
    for g in seed_from:
        if not os.path.exists(f'{RES}/v1/{g}.pkl'):
            continue          # first-revision results absent: all cells are simulated
        d = pickle.load(open(f'{RES}/v1/{g}.pkl', 'rb'))
        d = d['out'] if 'out' in d and isinstance(d['out'], dict) else d
        st.update(d)
    return st


def ensure(name, tasks, seed_from=(), procs=2, chunk=100):
    st = load(name, seed_from)
    todo = [t for t in tasks if key_of(t) not in st]
    print(name, 'cells', len(tasks), 'missing', len(todo), flush=True)
    if todo:
        st.update(run(todo, procs=procs, chunk=chunk))
    pickle.dump(st, open(f'{RES}/store_{name}.pkl', 'wb'))
    return st


def get(st, scen, N, pkw, rs, bs):
    return st[key_of((scen, N, pkw, rs, bs))]['res']
