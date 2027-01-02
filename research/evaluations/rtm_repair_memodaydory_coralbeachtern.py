"""Let past response likelihoods decide whether to use a learned transition law."""

import json

import numpy as np
import rtm_repair_memodaydory_lemonorchardjay as l
from rtm_repair_memodaydory_lemonorchardjay import e, j
from rtm_repair_memodaydory_wheatfieldchat import (
    Endpoint,
    ReadOnly,
    a,
    g,
    query,
    r,
    t,
    z,
)

SEEDS = range(264901001, 264901005)
OFF = np.ones(2) / 2


def release(seed, block, k, null=False):
    links = a.wiring(seed)[0]
    cut = r.split(seed, block, k)
    rng = a.stream(seed, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    extra = a.stream(seed, 86 + block, k).random(24)
    for n in range(24):
        old, now = a.draw(rw, k % 2, links)
        past = z.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = z.make(left, w, (2018, 2020), a.TRAIN, 0)
        p, q = action.integers(2, size=2).tolist()
        bits = (p, 1 - p, q)
        masked = (1, 1, 1 - (k // 2 % 2))
        options = tuple(
            g.option(right, cell, bit, u)
            for cell, bit, u in zip((b, b, c), bits, masked, strict=True)
        )
        style = int(noon.integers(2))
        final = tuple(query(last, j, style) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut or (k >= 4 and n + 1 > cut and extra[n] < 0.4):
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else t.e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < (0.5 if null else prob):
            mode ^= 1


def confidence(part, prior, log_off):
    log = part[1]
    peak = log.max()
    evidence = peak + np.log(l.soft(prior) @ np.exp(log - peak))
    return l.soft(np.array([evidence, log_off]))[0]


def blend(part, prior, log_off):
    prob = confidence(part, prior, log_off)
    return prob * l.mix(part, prior) + (1 - prob) * OFF


def pending(trace, prior):
    clean, fault = l.restore(trace)
    explicit = l.walk(trace, direct=True)
    old = e.d.b.exact([row for row, ev in trace])
    out = []
    trust = 0.5
    baseline = 0.0
    for n, ((row, ev), part, ref) in enumerate(
        zip(trace, clean, explicit, strict=True)
    ):
        assert all(np.max(abs(x - y)) < 1e-11 for x, y in zip(part, ref, strict=True))
        mat, pool = row[3], row[5]
        trained = l.mix(part, prior)
        cur = trust * trained + (1 - trust) * OFF
        ext = blend(ref, prior, baseline)
        assert (
            np.max(abs(cur - ext)) < 1e-11
            and abs(trust - confidence(ref, prior, baseline)) < 1e-11
        )
        pred = {
            "memory": cur,
            "trained": trained,
            "now": OFF,
            "half": (trained + OFF) / 2,
        }
        ids = {name: g.pick(mat, p, pool) for name, p in pred.items()}
        ids.update(
            direct=j.p.h.pooled(mat, pool, ext),
            opposite=g.pick(mat, cur[::-1], pool),
            late=e.d.b.late(mat, pool, cur),
            legacy=old[n][0],
        )
        test = n in (6, 12, 18)
        diag = {
            "revision": int(test),
            "restored": int(
                test
                and g.pick(mat, blend(fault[n], prior, baseline), pool) != ids["memory"]
            ),
            "trust": round(1e9 * trust),
            "weak": int(trust < 0.25),
            "strong": int(trust > 0.75),
        }
        for k, v in pred.items():
            diag["log_" + k] = round(1e9 * np.log(v @ ev))
        assert ids["direct"] == ids["memory"] and not row[1].done
        out.append((row, ids, diag))
        trust = trust * (trained @ ev) / (cur @ ev)
        baseline += np.log(OFF @ ev)
    return out


def trial(seed, k, counts, prior):
    records = [
        pending(
            l.sample(seed, 4, k, counts, lambda *args, t=t: release(*args, t)), prior
        )
        for t in (False, True)
    ]
    main, alt = (l.grade(seed, k, rows) for rows in records)
    for x, y in zip(*records, strict=True):
        assert x[0][0] == y[0][0] and x[0][1].checked == y[0][1].checked
    main.update(null=alt)
    return main


def batch(seed):
    params = l.train(seed)
    return [trial(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
