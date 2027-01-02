"""Choose checks for learned downstream utility and one subsequent decision."""

import json
from fractions import Fraction as F

import numpy as np
import rtm_repair_memodaydory_silvermosswren as d
from rtm_repair_memodaydory_silvermosswren import APPLY, WAVE, X, a, close, m

SEEDS = range(247301001, 247301005)
VALUES = np.array([-1.0, -0.5, 1.0])
ARMS = ("plan", "now", "common", "local", "usual")


def code(j):
    return (m.SIGNS[j].reshape(-1, 6).T[:, None, :] == VALUES[None, :, None]).astype(
        float
    )


MAP = [code(i) for i in range(4)]


def mass(post, j):
    return np.einsum("ksh,rh->krs", MAP[j], post.transpose(1, 0, 2).reshape(5, -1))


def joint(post, j):
    w = post.transpose(1, 0, 2).reshape(5, -1)
    return np.einsum("ksh,lvh,rh->klrsv", MAP[j], MAP[j + 1], w, optimize=True)


def indices(j):
    # Integer gather for the independent implementation.
    key = m.SIGNS[j].transpose(2, 0, 1)[:, :, None, :]
    return (
        np.searchsorted(VALUES, key) + 3 * np.arange(5)[None, None, :, None]
    ).reshape(6, -1)


def features(pos, neg, dist, ctx, ix):
    cell = 3 * ctx[ix, None] + np.arange(3)

    def slope(h, l):
        return (
            0.5
            * ((h + l)[:, :, None, None] + (h - l)[:, :, None, None] * m.GRID[:, None])
            * VALUES
        )

    mu = slope(pos[1][:, ix].T, neg[1][:, ix].T)
    cross = slope(pos[2][:, ix].T, neg[2][:, ix].T)
    mean = pos[0][ix, None, None, None] * m.GRID[:, None]
    strength = cross - mean * mu
    scale = ((dist[ix] - dist[ix, :, ::-1]) ** 2).sum(2).mean(1)[:, None, None, None]
    fan = [
        1.0,
        np.arange(3)[None, :, None, None] == 1,
        np.arange(3)[None, :, None, None] == 2,
        mean,
        mu,
        cross,
        mean * mu,
        scale,
        strength**2,
        mu**2,
        scale * strength**2,
    ]
    for q in (strength, -strength):
        for u in (0.0, 0.15, 0.35):
            fan.append(np.maximum(q - u, 0.0))
    return cell, mu, np.stack(np.broadcast_arrays(*fan), axis=-1)


def gather(table, cells, j):
    coded = indices(j)[cells]
    return np.take_along_axis(table.reshape(len(cells), 3, 15), coded, axis=2)


def pairs(ctx, ids, future):
    left = []
    right = []
    for c in (0, 1):
        x = np.flatnonzero(ctx[ids] == c)
        y = future[ctx[future] == c]
        n = min(len(x), len(y))
        left.extend(x[:n])
        right.extend(y[:n])
    return np.array(left, int), np.array(right, int)


def bonus(v, signal):
    c = v[:, None, :]
    return 0.5 * ((c + signal).max(-1) + (c - signal).max(-1)) - v.max(-1)[:, None]


def logits(pos, neg, dist, ctx, ids, future, post, j, beta, direct=False):
    def values(ix, index):
        cells, mu, feat = features(pos, neg, dist, ctx, ix)
        per = np.einsum("narsf,nf->nars", feat, beta[ctx[ix]])
        if direct:
            ev = gather(per, cells, index) @ post.ravel()
        else:
            ev = np.einsum("nars,nars->na", per, mass(post, index)[cells])
        return cells, mu, per, ev

    base, p, _, cur = values(ids, j)
    gain = np.zeros_like(cur)
    left, right = pairs(ctx, ids, future)
    if len(left):
        cells, _, q, expected = values(right, j + 1)
        if direct:
            old = gather(p[left], base[left], j)
            new = gather(q, cells, j + 1)
            u = np.einsum("nah,nbh,h->nab", old, new, post.ravel())
            up = (1 + old) * post.ravel()
            low = (1 - old) * post.ravel()
            value = (
                sum(
                    np.einsum("nah,nbh->nab", weights, new).max(-1)
                    for weights in (up, low)
                )
                / 2
            )
            inc = value - expected.max(-1)[:, None]
            close(inc, bonus(expected, u))
        else:
            both = joint(post, j)[base[left, :, None], cells[:, None, :]]
            u = np.einsum("nabrst,nars,nbrt->nab", both, p[left], q)
            inc = bonus(expected, u)
        assert inc.min() > -1e-11
        gain[left] = np.maximum(inc, 0.0)
    return cur, gain


def collect(seed, k, model, moving):
    pos, neg, ctx, live, ask, _, _, dist, finish, _, events, mem, _, _ = d.start(
        seed, k, model, moving
    )
    pick = a.fresh(seed, 82).integers(3, size=len(X))
    inputs = []
    old = np.full(len(X), 0.5)
    new = old.copy()
    for j in (1, 2, 3):
        mask = APPLY & live & (WAVE == j)
        ix = X[mask]
        state = d.adjust(mem.mass(), 0.5)
        cells, _, feat = features(pos, neg, dist, ctx, ix)
        pair = np.arange(len(ix)), pick[ix]
        x = np.einsum("nrs,nrsf->nf", mass(state, j)[cells[pair]], feat[pair])
        inputs.append(x)
        row = m.channels(pos, neg, ctx, m.moments(state, j))
        old[ix] = 0.55 + 0.45 * row[0][ix]
        command = np.where(mask, pick, 3)
        reply = ask(command)
        new[ix] = m.direction(row, command, reply)[ix]
        if j < 3:
            events.append(m.event(pos, neg, ctx, command, reply))
            mem.write(j, events[-1])
    forecasts = [m.forecast(q, dist) for q in (old, new)]
    gap, mode, _ = finish()
    loss = [m.measure(p[X, mode], gap)[0] for p in forecasts]
    keep = APPLY & live
    return np.vstack(inputs), ctx[keep], (loss[0] - loss[1])[keep]


def train(blocks):
    x, c, y = (np.concatenate(t) for t in zip(*blocks, strict=True))

    def fit(ids, anchor=None):
        v = x[ids]
        target = y[ids]
        penalty = 0.005 + (0.025 if anchor is not None else 0.0)
        gram = v.T @ v / len(v) + np.eye(v.shape[1]) * penalty
        rhs = v.T @ target / len(v)
        if anchor is not None:
            rhs += 0.025 * anchor
        beta = np.linalg.solve(gram, rhs)
        close(gram @ beta, rhs)
        return beta

    pooled = fit(np.ones(len(x), bool))
    local = np.stack([fit(c == j) for j in range(2)])
    blend = np.stack([fit(c == j, pooled) for j in range(2)])
    return {
        "common": np.stack([pooled, pooled]),
        "local": local,
        "plan": blend,
        "now": blend,
        "usual": blend,
    }, [len(y), int((y > 0).sum()), int((y < 0).sum())]


def future_ids(live, j):
    return X[APPLY & live & (WAVE == j + 1)]


def decision(public, hist, events, mem, j, beta, arm):
    pos, neg, dist, ctx, live, score = public
    ids = X[APPLY & live & (WAVE == j)]
    nxt = future_ids(live, j) if arm not in ("now", "usual") else X[:0]
    post = d.adjust(mem.mass(), 0.5)
    ref = d.expanded(m.replay(hist, events), 0.5)
    close(post, ref)
    row = m.channels(pos, neg, ctx, m.moments(post, j))
    alt = m.explicit(pos, neg, ctx, ref, j)
    if arm == "usual":
        left, right = score(row)[:, ids].T, score(alt)[:, ids].T
        gain = np.zeros_like(left)
    else:
        left, gain = logits(pos, neg, dist, ctx, ids, nxt, post, j, beta)
        right, extra = logits(pos, neg, dist, ctx, ids, nxt, ref, j, beta, True)
        close(gain, extra)
        right = right + extra
    close(left + gain, right)
    take = m.best((left + gain).T)
    np.testing.assert_array_equal(take, m.best(right.T))
    info = [
        int((take != m.best(left.T)).sum()),
        int((gain > 1e-12).any(1).sum()),
        len(pairs(ctx, ids, nxt)[0]),
    ]
    return ids, take, row, alt, info, m.moments(post, j)[1]


def repair(public, hist, events, mem, beta):
    cells, z = events[-1]
    if not len(z):
        return []
    init = mem.mass()
    old = cells[:1], z[:1]
    new = cells[:1], -z[:1]
    short = cells[1:], z[1:]
    changed = cells, np.vstack([-z[:1], z[1:]])
    out = []
    for scale, what, block in [
        (-1, old, short),
        (1, new, changed),
        (-1, new, short),
        (1, old, events[-1]),
    ]:
        mem.write(1, what, scale)
        out.append(decision(public, hist, events[:-1] + [block], mem, 2, beta, "plan"))
    close(init, mem.mass())
    np.testing.assert_array_equal(out[0][1], out[2][1])
    return out


def execute(seed, k, model, moving, beta, arm):
    pos, neg, ctx, live, ask, audit, score, dist, finish, hist, events, mem, act, y = (
        d.start(seed, k, model, moving)
    )
    public = pos, neg, dist, ctx, live, score
    prob = {
        n: np.full(len(X), 0.5)
        for n in ("value", "value_direct", "standard", "zero", "opposite")
    }
    total = np.zeros(3, int)
    edits = []
    corrected = {}
    for j in (1, 2, 3):
        if j == 2 and arm == "plan":
            edits = repair(public, hist, events, mem, beta)
        ids, take, row, alt, info, sign = decision(
            public, hist, events, mem, j, beta, arm
        )
        if j == 2 and edits:
            np.testing.assert_array_equal(edits[-1][1], take)
        total += info
        mask = APPLY & (WAVE == j)
        cmd = np.full(len(X), 3, int)
        cmd[ids] = act[ids] = take
        reply = ask(cmd)
        y[ids] = reply[ids]
        rows = {"value": row, "value_direct": alt}
        for name, rule in (
            ("standard", "memory"),
            ("zero", "zero"),
            ("opposite", "opposite"),
        ):
            rows[name] = a.channels(
                pos, neg, a.distribution(mem.log, rule), rule, False
            )[0]
        for n, v in rows.items():
            prob[n][mask] = m.direction(v, cmd, reply)[mask]
        if j == 2:
            for i, (_, _, x, z, _, _) in enumerate(edits):
                for suffix, mat in (("", x), ("_direct", z)):
                    corrected["check" + str(i) + suffix] = m.direction(mat, cmd, reply)[
                        mask
                    ]
        if j < 3:
            events.append(m.event(pos, neg, ctx, cmd, reply))
            mem.write(j, events[-1])
    for key, q in corrected.items():
        prob[key] = prob["value"].copy()
        prob[key][APPLY & (WAVE == 2)] = q
    seen_gap = []

    def public_end():
        gap, mode, read = finish()
        seen_gap.append(gap.copy())
        return gap, mode, read

    _, _, forecasts = d.summarize(prob, dist, public_end, "value")
    if edits:
        for l, rhs in (("check0", "check2"), ("check3", "value")):
            close(forecasts[l][0], forecasts[rhs][0])
            for u, v in zip(forecasts[l][1:], forecasts[rhs][1:], strict=True):
                np.testing.assert_array_equal(u, v)
    _t, slot, goal, seen = audit()
    np.testing.assert_array_equal(seen, live)
    np.testing.assert_array_equal(act < 3, live)
    if moving:
        grade = [goal, int(sign[slot] * goal > 1e-12)]
    else:
        truth = m.BACK[a.assignment(seed, k, 78)]
        grade = [int((truth > 0).sum()), int(((truth > 0) & (sign < -1e-12)).sum())]
    return forecasts, act, y, seen_gap[0], total.tolist(), grade, int(bool(edits))


def validate(seed, k, model, moving, trained):
    reports = {n: execute(seed, k, model, moving, trained[n], n) for n in ARMS}
    main, act, y, gap, _, _, edits = reports["plan"]
    pred = {n: v[0]["value"] for n, v in reports.items()}
    pred.update(
        plan_direct=main["value_direct"],
        action=main["standard"],
        zero=main["zero"],
        opposite=main["opposite"],
        usualBase=reports["usual"][0]["standard"],
    )
    scores = {n: m.compare(pred["plan"], v, m.masks(gap)) for n, v in pred.items()}
    choices = {}
    grade = {}
    changes = {}
    for name, (_, take, observed, public, diag, flags, _) in reports.items():
        same = take == act
        np.testing.assert_array_equal(act < 3, take < 3)
        np.testing.assert_array_equal(y[same], observed[same])
        np.testing.assert_array_equal(public, gap)
        choices[name] = int((~same).sum())
        grade[name] = flags
        changes[name] = diag
    return {
        "moving": moving,
        "k": k,
        "eligible": [int(t.sum()) for t in m.masks(gap)[1:]],
        "scores": scores,
        "choice": choices,
        "grade": grade,
        "changes": changes,
        "edits": edits,
        "calls": int((act < 3).sum()),
    }


def batch(seed):
    models = m.fit(seed)
    blocks = [
        collect(seed + off + 100 * k, k, model, off >= 70)
        for off in (60, 65, 70, 75)
        for k, model in enumerate(models)
    ]
    trained, audit = train(blocks)
    rows = [
        validate(seed + off + 100 * k, k, model, off == 85, trained)
        for off in (80, 85)
        for k, model in enumerate(models)
    ]
    return {"learn": audit, "rows": rows}


def example():
    def score(ps, v):
        mu = sum(x * y for x, y in zip(ps, v, strict=True))
        return [
            str(sum(x * (y - mu) ** 2 for x, y in zip(ps, v, strict=True))),
            str((sum(x * abs(y) for x, y in zip(ps, v, strict=True)) - abs(mu)) / 2),
        ]

    return [
        score([F(1, 2)] * 2, [F(7, 8), F(1, 8)]),
        score([F(11, 12), F(1, 12)], [F(13, 22), -F(1, 2)]),
    ]


def study(seeds):
    return {"example": example(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
