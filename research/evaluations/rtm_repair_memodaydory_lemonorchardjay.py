"""Estimate a distribution of paired transition probabilities from live evidence."""

import json

import numpy as np
import rtm_repair_memodaydory_wheatfieldchat as h
from rtm_repair_memodaydory_wheatfieldchat import a, e, g, j, u, z

SEEDS = range(264701001, 264701005)
RATES = np.array(
    [(x, y) for x in (0.025, 0.075, 0.175, 0.325) for y in (0.575, 0.725, 0.825, 0.925)]
)
ARMS = ("memory", "direct", "uniform", "locked", "now", "opposite", "late", "legacy")


def sample(seed, b, k, counts, release=h.release):
    trace = []
    for n, event in enumerate(release(seed, b, k)):
        menu = []

        def policy(tabs, bits, pool, n=n, menu=menu):
            menu.append(tabs)
            return (n + b) % 3

        row = h.pull(z.law(counts[event[0].flag]), event, policy)
        ev = menu[0][row[2], int(row[7][3])].sum(1)
        assert np.max(abs(ev / ev.sum() - row[3].sum(1))) < 1e-12
        trace.append((row, ev))
    assert len(trace) == 24
    return trace


def start(direct=False, rates=RATES):
    return np.stack([u.expanded() if direct else u.start() for _ in rates])


def advance(state, ev, signs, direct=False, rates=RATES):
    n = len(signs)
    flip = np.stack(
        [
            rates[:, [signs[-1 - k], 1 - signs[-1 - k]]]
            if n > k
            else np.repeat(rates.mean(1, keepdims=True), 2, axis=1)
            for k in range(3)
        ],
        axis=1,
    )
    post = state * ev
    total = post.reshape(len(rates), -1).sum(1)
    post = post / total.reshape((-1,) + (1,) * (post.ndim - 1))
    if direct:
        cuts = np.arange(6, 19)
        hazard = np.stack([cuts == n, (cuts == n) + 0.4 * (cuts < n)])[
            None, :, :, None, None, None
        ]
        data = post * (1 - hazard) + post[:, :, :, :, ::-1] * hazard
        mat = np.stack([1 - flip, flip, flip, 1 - flip], -1).reshape(
            len(rates), 3, 2, 2, 2
        )
        return np.einsum("ibtlom,ilomj->ibtloj", data, mat), total
    first, once, again = post.transpose(1, 0, 2, 3, 4)
    move = u.hazard(n) * first
    half = move[:, :, ::-1] * 0.5
    flow = np.stack(
        [first - move, once + half, 0.6 * again + 0.4 * again[:, :, ::-1] + half],
        axis=1,
    )
    q = flip[:, None, :, :, None]
    return flow * (1 - q) + flow[..., ::-1] * q, total


def soft(x):
    w = np.exp(x - x.max())
    return w / w.sum()


def train(seed, release=h.release):
    counts = u.m.train(seed, z.Clock)
    log = np.zeros(len(RATES))
    for block in range(4):
        for k in range(8):
            state = start()
            signs = []
            for row, ev in sample(seed, block, k, counts, release):
                signs.append(row[6])
                state, mass = advance(state, ev, signs)
                log += np.log(mass)
    return counts, log


def walk(trace, fault=False, direct=False):
    state = start(direct)
    log = np.zeros(len(RATES))
    signs = []
    out = []
    for n, (row, ev) in enumerate(trace):
        st = np.stack([u.compress(s, n) for s in state]) if direct else state
        out.append((st, log))
        signs.append(row[6] ^ int(fault and n in (3, 9, 15)))
        state, mass = advance(state, ev, signs, direct)
        log = log + np.log(mass)
    return out


def restore(trace):
    clean = walk(trace)
    fault = walk(trace, True)
    for flag in (False, True, False):
        ref = fault if flag else clean
        for row, again in zip(ref, walk(trace, flag), strict=True):
            assert all(
                x.tobytes() == y.tobytes() for x, y in zip(row, again, strict=True)
            )
    return clean, fault


def mix(pair, prior):
    st, log = pair
    return soft(log + prior) @ st.sum((1, 2, 3))


def pending(trace, prior, more=None):
    clean, fault = restore(trace)
    explicit = walk(trace, direct=True)
    old = e.d.b.exact([row for row, ev in trace])
    out = []
    for n, ((row, ev), part, ref) in enumerate(
        zip(trace, clean, explicit, strict=True)
    ):
        assert all(np.max(abs(x - y)) < 1e-11 for x, y in zip(part, ref, strict=True))
        mat, pool = row[3], row[5]
        cur = mix(part, prior)
        raw = mix(part, 0.0)
        fixed = soft(prior) @ part[0].sum((1, 2, 3))
        pick = lambda p, mat=mat, pool=pool: g.pick(mat, p, pool)
        ids = {
            "memory": pick(cur),
            "direct": j.p.h.pooled(mat, pool, mix(ref, prior)),
            "uniform": pick(raw),
            "locked": pick(fixed),
            "now": pick(np.ones(2) / 2),
            "opposite": pick(cur[::-1]),
            "late": e.d.b.late(mat, pool, cur),
            "legacy": old[n][0],
        }
        test = n in (6, 12, 18)
        diag = {
            "revision": int(test),
            "restored": int(test and pick(mix(fault[n], prior)) != ids["memory"]),
        }
        pred = {"memory": cur, "uniform": raw, "locked": fixed}
        if more:
            more(n, part, ref, prior, ev, ids, pred, diag, pick)
        for k, v in pred.items():
            diag["log_" + k] = round(1e9 * np.log(v @ ev))
        assert ids["direct"] == ids["memory"] and not row[1].done
        out.append((row, ids, diag))
    return out


def grade(seed, k, records):
    arms = tuple(records[0][1])
    pairs = []
    for row, ids, diag in records:
        _, service, i, _, out, _, _, _ = row
        assert tuple(ids) == arms and len(service.calls["same"]) == 2
        answers = {name: out[ix] for name, ix in ids.items()}
        result = service.grade({**answers, **dict(enumerate(out))})
        pairs.append(
            ({key: result[key] for key in arms}, dict.fromkeys(arms, i), answers, diag)
        )
    return g.r.summarize(pairs, arms, g.r.split(seed, 4, k))


def batch(seed):
    counts, prior = train(seed)
    return [
        grade(seed, k, pending(sample(seed, 4, k, counts), prior)) for k in range(8)
    ]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
