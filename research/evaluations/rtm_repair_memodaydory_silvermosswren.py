"""Separate evidence for a switch from prior odds and competing explanations."""

import json
from fractions import Fraction

import numpy as np
import rtm_repair_memodaydory_willowbankjay as b
from rtm_repair_memodaydory_willowbankjay import (
    APPLY,
    FRONT,
    PILOT,
    WAVE,
    X,
    a,
    close,
    m,
    r,
)

SEEDS = range(247101001, 247101005)
TOL = 1e-12
ARMS = ("independent", "half", "coupled")


def ratios():
    ratio = np.zeros((25, 10))
    ratio[0] = 1.0
    for i, (_, cell, new) in enumerate(m.STATES[1:], 1):
        active = np.isin(a.MODES, (1, 2))
        ratio[i] = np.where(
            active, 6.0 * ((cell % 3 == a.SOURCES - 1) & (new == 1)), 2.0 * (new == -1)
        )
    close(m.PRIOR @ ratio, np.ones(10))
    return ratio[:, None, :]


RATIO = ratios()


def adjust(post, amount):
    out = post * (1 + amount * (RATIO - 1))
    return out / out.sum()


def expanded(post, amount):
    # Construct the prior via the admissible state list for each historical hypothesis.
    weights = np.zeros_like(post)
    for h in range(10):
        src = int(a.SOURCES[h] - 1)
        possible = [
            i
            for i, (_, s, v) in enumerate(m.STATES)
            if i and ((s % 3 == src and v == 1) if a.MODES[h] in (1, 2) else v == -1)
        ]
        weights[0, :, h] = 0.5
        weights[possible, :, h] = 0.5 / len(possible)
    newprior = amount * weights + (1 - amount) * m.PRIOR[:, None, None]
    mass = (post / m.PRIOR[:, None, None]) * newprior
    return mass / mass.sum()


def odds(post, cell, goal):
    value = goal * m.SIGNS[3][:, None, :, cell]
    return float(
        np.log((post * np.maximum(value, 0)).sum())
        - np.log((post * np.maximum(-value, 0)).sum())
    )


def split(hist, events, t, slot, goal, post):
    # Grading only. No earlier action is changed when an observation is removed.
    rest = []
    evidence = []
    for j, (cells, z) in enumerate(events):
        selected = (j >= t) & (cells == slot)
        rest.append((cells[~selected], z[~selected]))
        evidence.append(z[selected])
    z = np.vstack(evidence)
    start = m.replay(hist, events[:1])
    outside = m.replay(hist, rest)
    w, l, f = [odds(p, slot, goal) for p in (start, outside, post)]
    ids = [m.STATES.index((t, slot, int(s))) for s in (goal, -goal)]
    close(outside[ids[0]], outside[ids[1]])
    pi = outside[ids[0]].sum(1)
    pi /= pi.sum()
    top, low = [float(pi @ np.prod(1 + v * z, axis=0)) for v in (goal, -goal)]
    bf = float(np.log(top / low))
    close(bf, np.log(post[ids[0]].sum() / post[ids[1]].sum()))
    outside2 = outside.copy()
    for j, (cells, mat) in enumerate(events):
        if j >= t:
            for row in mat[cells == slot]:
                outside2 *= 1 + row[:, None] * m.SIGNS[j][:, None, :, slot]
                outside2 /= outside2.sum()
    close(outside2, post)
    assert (f > TOL) == (m.moments(post, 3)[1][slot] * goal > TOL)
    category = (
        "hit"
        if f > TOL
        else "absent"
        if not len(z)
        else "against"
        if bf <= TOL
        else "prior"
        if l + bf <= TOL
        else "mixture"
    )
    return {"n": len(z), "terms": [w, l - w, bf, f - l - bf, f], "category": category}


def rational():
    F = Fraction
    q = [F(1, 2), F(1, 4), F(1, 4)]
    v = [1, -1, -F(1, 2)]
    z = -F(3, 20)

    def odds(x):
        return (x[1] + x[2] / 2) / x[0]

    post = [x * (1 + y * z) for x, y in zip(q, v, strict=True)]
    exact = odds(post)
    proxy = odds(q) * (1 - z) / (1 + z)
    assert proxy > 1 > exact
    return [str(x) for x in (odds(q), proxy, exact, exact / proxy)]


def start(seed, k, model, moving):
    pos, neg, loc, ctx, live, ask, audit, score, dist, finish = m.setup(
        seed, k, model, moving
    )
    front = np.where(live & FRONT, loc, 3)
    old = ask(front)
    hist = a.ledger(pos, neg, front, old, a.FRONT, False)[0].sum(0)
    mid = np.full(len(X), 3, int)
    ids = np.flatnonzero(live & PILOT)
    mid[ids] = r.coverage(a.information(pos, neg, ids, a.distribution(hist, "memory")))
    y = ask(mid)
    events = [m.event(pos, neg, ctx, mid, y)]
    mem = m.Memory(hist)
    mem.write(0, events[0])
    return (
        pos,
        neg,
        ctx,
        live,
        ask,
        audit,
        score,
        dist,
        finish,
        hist,
        events,
        mem,
        np.minimum(front, mid),
        old + y,
    )


def summarize(prob, dist, finish, ref):
    frozen = {key: m.forecast(p, dist) for key, p in prob.items()}
    gap, mode, read = finish()
    forecasts = {
        n: (*m.measure(v[X, mode], gap), read((prob[n], 1 - prob[n])))
        for n, v in frozen.items()
    }
    scores = {
        n: m.compare(forecasts[ref], z, m.masks(gap)) for n, z in forecasts.items()
    }
    for name in forecasts:
        if name.endswith("_direct"):
            base = name.removesuffix("_direct")
            close(forecasts[name][0], forecasts[base][0])
            for x, z in zip(forecasts[name][1:], forecasts[base][1:], strict=True):
                np.testing.assert_array_equal(x, z)
            assert scores[base][1:] == scores[name][1:]
    return [int(v.sum()) for v in m.masks(gap)[1:]], scores, forecasts


def execute(seed, k, model, moving):
    pos, neg, ctx, live, ask, audit, score, dist, finish, hist, events, mem, act, y = (
        start(seed, k, model, moving)
    )
    prob = {
        n + suffix: np.full(len(X), 0.5) for n in ARMS for suffix in ("", "_direct")
    }
    signs = {}
    for j in (1, 2, 3):
        mask = APPLY & (WAVE == j)
        ids = np.flatnonzero(live & mask)
        picked, _, _ = b.compare(
            mem, hist, events, (pos, neg, ctx, score, ids), j, "active"
        )
        post = mem.mass()
        ref = m.replay(hist, events)
        heads = {}
        for name, lam in zip(ARMS, (0.0, 0.5, 1.0), strict=True):
            belief = adjust(post, lam)
            alt = expanded(ref, lam)
            close(belief, alt)
            mom = m.moments(belief, j)
            heads[name] = m.channels(pos, neg, ctx, mom)
            heads[name + "_direct"] = m.explicit(pos, neg, ctx, alt, j)
            if j == 3:
                signs[name] = mom[1].copy()
        command = np.full(len(X), 3, int)
        command[ids] = act[ids] = picked
        reply = ask(command)
        y[ids] = reply[ids]
        for name, row in heads.items():
            prob[name][mask] = m.direction(row, command, reply)[mask]
        if j < 3:
            events.append(m.event(pos, neg, ctx, command, reply))
            mem.write(j, events[-1])
    eligible, scores, _ = summarize(prob, dist, finish, "independent")
    t, slot, goal, seen = audit()
    np.testing.assert_array_equal(live, seen)
    np.testing.assert_array_equal(act < 3, live)
    out = {
        "k": k,
        "moving": moving,
        "calls": int(live.sum()),
        "eligible": eligible,
        "scores": scores,
    }
    if moving:
        detail = split(hist, events, t, slot, goal, post)
        hits = {n: int(v[slot] * goal > TOL) for n, v in signs.items()}
        assert hits["independent"] == int(detail["category"] == "hit")
        out.update(detail=detail, goal=goal, t=t, hits=hits)
    else:
        truth = m.BACK[a.assignment(seed, k, 78)]
        out.update(
            positive=int((truth > 0).sum()),
            fp={n: int(((truth > 0) & (v < -TOL)).sum()) for n, v in signs.items()},
        )
    return out


def batch(seed):
    models = m.fit(seed)
    return [
        execute(seed + offset + 100 * k, k, model, offset == 95)
        for offset in (90, 95)
        for k, model in enumerate(models)
    ]


def study(seeds):
    return {"counterexample": rational(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
