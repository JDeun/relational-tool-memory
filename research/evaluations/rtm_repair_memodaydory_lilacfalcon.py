"""Test bitwise repair of a carried state under three batch layouts."""

import json

import numpy as np
import rtm_repair_memodaydory_honeyprion as e
import torch

s, r, t = e.s, e.r, e.t
SEEDS = range(70701001, 70701003)
MODES = ("second", "direct")


def groups(ix, n, kind):
    assert n % 16 == 0
    if not len(ix):
        return []
    if kind == "compact":
        return np.pad(ix, (0, (-len(ix)) % 16), mode="edge").reshape(-1, 16)
    if kind == "aligned":
        return 16 * np.unique(ix // 16)[:, None] + np.arange(16)
    raise ValueError(kind)


def rebuild(base, data, p, mode):
    return torch.cat([t.states(base, x, p, mode) for x in data.split(16)])


def repair(base, old, data, ix, pos, p, mode, kind):
    if kind == "dynamic":
        return e.patch(base, old, data, ix, pos, p, mode), len(ix) * (4 - pos)
    new = old.clone()
    blocks = groups(ix, len(old), kind)
    written = np.zeros(len(old), bool)
    written[ix] = True
    for block in blocks:
        h = old[block, pos - 1] if pos else None
        path = t.states(base, data[block, pos:], p, mode, start=h)
        target, which = np.unique(block, return_index=True)
        mask = written[target]
        new[target[mask], pos:] = path[which[mask]]
    return new, len(blocks) * 16 * (4 - pos)


def compare(a, b):
    same = e.check(a, b, slice(None))
    error = max(float(np.max(abs(x - y))) for x, y in zip(a[0], b[0], strict=True))
    return int(same), error


def audit(system, b, z, edited, ix, pos, mode):
    m, coeff, base, bank = system
    p = bank[mode]
    x, sign, ref = t.pack(s.inputs(m, edited), coeff)
    y = t.vec(s.encode(b.ledger))
    big = [t.states(base, v, p, mode) for v in (x, y)]
    small = [rebuild(base, v, p, mode) for v in (x, y)]
    q = b.query
    action = e.forecast(m, q, big[0], sign, ref, p)
    assert np.array_equal(action, e.forecast(m, q, small[0], sign, ref, p))
    obs = t.w.probe(q, z, action)

    def snapshot(h):
        return e.forecast(m, q, h, sign, ref, p, action, obs)

    initial = [snapshot(v) for v in big]
    canon = [snapshot(v) for v in small]
    out = {"initial": compare(initial[0], canon[0])}
    compare(initial[1], canon[1])
    other = np.ones(len(x), bool)
    other[ix] = False
    for kind in ("dynamic", "compact", "aligned"):
        refstates, expected = (big, initial) if kind == "dynamic" else (small, canon)
        h = refstates[0]
        assert e.check(expected[0], expected[1], other)
        rows = []
        for j, v in [(1, y), (0, x), (1, y)]:
            h, cost = repair(base, h, v, ix, pos, p, mode, kind)
            check = snapshot(h)
            assert e.check(expected[0], check, other)
            exact, err = compare(check, expected[j])
            if kind == "aligned":
                assert exact
            rows.append([exact, err, cost])
        out[kind] = rows
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    system, gen = t.fit(rng, seed, MODES)
    result = []
    for i in range(5):
        b, z = s.batch(rng, 128, i)
        ix = 4 * np.arange(128) + rng.integers(4, size=128)
        pos = (seed + i) % 4
        out = {}
        for k in ("late", "error"):
            edited, rows = e.delayed(b, ix, pos, k)
            out[k] = {
                mode: audit(system, b, z, edited, rows, pos, mode) for mode in MODES
            }
        result.append(out)
    return {"env": result, "general": gen}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
