"""Design one batch of checks using conditional-source covariance, then update exact beliefs."""

import json
from fractions import Fraction as F

import numpy as np
import rtm_repair_memodaydory_sprucehilltern as m
from rtm_repair_memodaydory_sprucehilltern import (
    APPLY,
    FRONT,
    PILOT,
    WAVE,
    X,
    a,
    close,
    r,
)

SEEDS = range(246301001, 246301005)
ARMS = ("active", "usual", "repeated", "variance")


def proof():
    prior = {1: F(3, 4), -1: F(1, 4)}
    p0 = F(3, 4)
    residual = 1 - F(1, 4)
    linear = p0
    ans = []
    import itertools

    for n in (1, 2):
        v = linear / 4 + residual
        linear -= linear**2 / 4 / v
        exact = F(0)
        for obs in itertools.product([-1, 1], repeat=n):
            joint = prior.copy()
            for y in obs:
                for s in joint:
                    joint[s] *= F(2 + s * y, 4)
            total = sum(joint.values())
            mean = (joint[1] - joint[-1]) / total
            exact += total * (1 - mean**2)
        ans.append([str(linear), str(exact)])
    assert ans == [["3/5", "3/5"], ["1/2", "27/56"]]
    return ans


def prior(post, j, direct):
    signs = np.broadcast_to(m.SIGNS[j][:, None], (*post.shape, 6))
    f = np.concatenate([signs, signs * m.GRID[None, :, None, None]], axis=-1).reshape(
        -1, 12
    )
    w = post.ravel()
    mean = w @ f
    if direct:
        v = f - mean
        P = v.T @ (w[:, None] * v)
        second = P + np.outer(mean, mean)
    else:
        second = f.T @ (w[:, None] * f)
        P = second - np.outer(mean, mean)
    return P, second


def direct_cov(p, chosen, noise):
    if not chosen:
        return p
    h = np.stack(chosen)
    z = h @ p
    return p - z.T @ np.linalg.solve(z @ h.T + np.diag(noise), z)


def design(pos, neg, ctx, score, post, j, ids, arm, direct=False):
    if direct:
        row = m.explicit(pos, neg, ctx, post, j)
    else:
        row = m.channels(pos, neg, ctx, m.moments(post, j))
    basic = score(row)[:, ids]
    if j == 3 or arm == "usual":
        return m.best(basic), row
    p, second = prior(post, j, direct)
    state = p.copy()
    selected = []
    noise = []
    choices = []
    key = np.arange(3)
    for t, i in enumerate(ids):
        if direct and arm != "repeated":
            state = direct_cov(p, selected, noise)
        cell = 3 * ctx[i] + key
        h = np.zeros((3, 12))
        hi, lo = pos[1][:, i], neg[1][:, i]
        h[key, cell] = (hi + lo) / 2
        h[key, cell + 6] = (hi - lo) / 2
        resid = 1 - ((h @ second) * h).sum(1)
        assert np.all(resid > 1e-12)
        cov = h @ state
        var = resid + (cov * h).sum(1)
        assert min(var) > 0
        gain = (cov[:, :6] ** 2).sum(1) / var
        value = gain if arm == "variance" else basic[:, t] + 0.1 * gain
        ix = int(m.best(value))
        choices.append(ix)
        if arm != "repeated":
            selected.append(h[ix])
            noise.append(resid[ix])
            if not direct:
                state = state - np.outer(cov[ix], cov[ix]) / var[ix]
    if not direct and arm != "repeated":
        close(state, direct_cov(p, selected, noise))
    return np.array(choices, int), row


def compare(mem, hist, events, public, j, arm):
    post = mem.mass()
    reference = m.replay(hist, events)
    close(post, reference)
    left, row = design(*public[:4], post, j, public[4], arm)
    right, other = design(*public[:4], reference, j, public[4], arm, True)
    np.testing.assert_array_equal(left, right)
    for x, y in zip(row, other, strict=True):
        close(x, y)
    return left, row, other


def restore(mem, hist, events, public):
    cells, z = events[-1]
    if not len(z):
        return []
    saved = mem.mass()
    first = (cells[:1], z[:1])
    altered = (first[0], -first[1])
    short = (cells[1:], z[1:])
    replacement = (cells, np.vstack([-z[:1], z[1:]]))
    outputs = []
    for scale, part, end in [
        (-1, first, short),
        (1, altered, replacement),
        (-1, altered, short),
        (1, first, events[-1]),
    ]:
        mem.write(1, part, scale)
        outputs.append(compare(mem, hist, events[:-1] + [end], public, 2, "active"))
    close(saved, mem.mass())
    np.testing.assert_array_equal(outputs[0][0], outputs[2][0])
    return outputs


def execute(seed, k, model, moving, arm):
    pos, neg, loc, ctx, live, ask, audit, score, dist, finish = m.setup(
        seed, k, model, moving
    )
    front = np.where(live & FRONT, loc, 3)
    old = ask(front)
    hist = a.ledger(pos, neg, front, old, a.FRONT, False)[0].sum(0)
    mid = np.full(len(X), 3, int)
    ids = np.flatnonzero(live & PILOT)
    mid[ids] = r.coverage(a.information(pos, neg, ids, a.distribution(hist, "memory")))
    act = np.minimum(front, mid)
    y = old + ask(mid)
    events = [m.event(pos, neg, ctx, mid, y)]
    mem = m.Memory(hist)
    mem.write(0, events[0])
    prob = {
        name: np.full(len(X), 0.5)
        for name in ("internal", "direct", "fixed", "zero", "reverse")
    }
    signs = []
    edits = []
    for j in (1, 2, 3):
        mask = APPLY & (WAVE == j)
        ids = np.flatnonzero(live & mask)
        public = pos, neg, ctx, score, ids
        if j == 2 and arm == "active":
            edits = restore(mem, hist, events, public)
        picked, row, peer = compare(mem, hist, events, public, j, arm)
        if j == 2 and edits:
            np.testing.assert_array_equal(edits[-1][0], picked)
        signs.append(m.moments(mem.mass(), j)[1])
        command = np.full(len(X), 3, int)
        command[ids] = act[ids] = picked
        reply = ask(command)
        y[ids] = reply[ids]
        rows = {"internal": row, "direct": peer}
        for name, rule in (
            ("fixed", "memory"),
            ("zero", "zero"),
            ("reverse", "opposite"),
        ):
            rows[name] = a.channels(
                pos, neg, a.distribution(mem.log, rule), rule, False
            )[0]
        for name, x in rows.items():
            prob[name][mask] = m.direction(x, command, reply)[mask]
        events.append(m.event(pos, neg, ctx, command, reply))
        mem.write(j, events[-1])
    close(mem.mass(), m.replay(hist, events))
    close(prob["internal"], prob["direct"])
    signs.append(m.moments(mem.mass(), 3)[1])
    frozen = {n: m.forecast(p, dist) for n, p in prob.items()}
    gap, mode, read = finish()

    def raw(q):
        return read((q, 1 - q))

    predictions = {
        n: (*m.measure(val[X, mode], gap), raw(prob[n])) for n, val in frozen.items()
    }
    close(predictions["internal"][0], predictions["direct"][0])
    for j in range(1, 4):
        np.testing.assert_array_equal(
            predictions["internal"][j], predictions["direct"][j]
        )
    if edits:
        full = []
        for _, row, peer in edits:
            ans = []
            for mat in (row, peer):
                p = prob["internal"].copy()
                mask = APPLY & (WAVE == 2)
                p[mask] = m.direction(mat, act, y)[mask]
                ans.append(raw(p))
            np.testing.assert_array_equal(*ans)
            full.append(ans[0])
        np.testing.assert_array_equal(full[0], full[2])
        np.testing.assert_array_equal(full[-1], predictions["internal"][3])
    t, slot, goal, seen = audit()
    assert np.array_equal(seen, live) and np.array_equal(live, act < 3)
    key = 3 * ctx + act
    uses = APPLY & live & (WAVE < 3)
    counts = np.bincount(key[uses], minlength=6)
    diagnostic = [int((counts == 0).sum()), int(uses.sum()), int(live.sum())]
    if moving:
        take = uses & (key == slot) & (WAVE >= t)
        diagnostic.extend(
            [
                goal,
                int(take.sum()),
                int(signs[2][slot] * goal > 1e-12),
                int(signs[3][slot] * goal > 1e-12),
            ]
        )
    else:
        h = a.assignment(seed, k, 78)
        truth = m.BACK[h]
        diagnostic.extend(
            [
                int((truth > 0).sum()),
                int(((signs[2] < -1e-12) & (truth > 0)).sum()),
                int((truth < 0).sum()),
                int(((signs[2] < -1e-12) & (truth < 0)).sum()),
            ]
        )
    return predictions, diagnostic, gap, act, y, bool(edits)


def validation(seed, k, model, moving):
    logs = {n: execute(seed, k, model, moving, n) for n in ARMS}
    main, _, gap, act, y, edited = logs["active"]
    choices = {}
    signals = {}
    pred = {}
    for n, (values, diag, label, take, obs, _) in logs.items():
        np.testing.assert_array_equal(gap, label)
        np.testing.assert_array_equal(act < 3, take < 3)
        np.testing.assert_array_equal(y[take == act], obs[take == act])
        choices[n] = int((act != take).sum())
        signals[n] = diag
        pred[n] = values["internal"]
        pred[n + "Fixed"] = values["fixed"]
    pred.update(direct=main["direct"], zero=main["zero"], reverse=main["reverse"])
    scores = {n: m.compare(pred["active"], v, m.masks(gap)) for n, v in pred.items()}
    assert scores["direct"][1:] == scores["active"][1:]
    return {
        "k": k,
        "moving": moving,
        "choice": choices,
        "eligible": [int(t.sum()) for t in m.masks(gap)[1:]],
        "edited": edited,
        "scores": scores,
        "signals": signals,
    }


def batch(seed):
    models = m.fit(seed)
    return [
        validation(seed + offset + 100 * k, k, model, offset == 95)
        for offset in (90, 95)
        for k, model in enumerate(models)
    ]


def study(seeds):
    return {"moments": proof(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
