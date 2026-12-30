"""Two actual checks can jointly change decisions that neither would change alone."""

import json
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_sandharborchat as t
from rtm_repair_memodaydory_sandharborchat import APPLY, WAVE, X, close, d, m

SEEDS = range(247501001, 247501005)
MODES = ("plan", "add", "now")
PAIRS = list(product((-1.0, 1.0), repeat=2))


def gains(w, first, second, values, direct):
    # Rows of values index future (position, action). Columns index latent hypotheses.
    future = values.reshape(-1, len(w))

    def best(weights):
        return (weights @ future.T).reshape(len(weights), -1, 3).max(2).sum(1)

    anchor = best(w[None])[0]

    def single(z):
        return 0.5 * (best(w * (1 + z)) + best(w * (1 - z))) - anchor

    separate = single(first)[:, None] + single(second)[None, :]
    if direct:
        total = (
            sum(
                best(
                    w
                    * ((1 + s * first[:, None]) * (1 + q * second[None, :])).reshape(
                        9, -1
                    )
                )
                for s, q in PAIRS
            )
            * 0.25
        )
    else:
        # Constant, two first moments and the mixed moment suffice.
        f = future * w
        base = f.sum(-1)
        a = first @ f.T
        b = second @ f.T
        ab = ((first[:, None] * second[None, :]).reshape(9, -1) @ f.T).reshape(3, 3, -1)
        total = (
            sum(
                (base + s * a[:, None] + q * b[None, :] + s * q * ab)
                .reshape(9, -1, 3)
                .max(2)
                .sum(1)
                for s, q in PAIRS
            )
            * 0.25
        )
    paired = total.reshape(3, 3) - anchor
    assert min(separate.min(), paired.min()) >= -1e-11
    return np.maximum(paired, 0.0), np.maximum(separate, 0.0)


def plan(public, ids, post, j, beta, arm, direct):
    pos, neg, dist, ctx, live, _ = public
    future = t.future_ids(live, j)

    def values(ix, v):
        cells, mu, feat = t.features(pos, neg, dist, ctx, ix)
        per = np.einsum("narsf,nf->nars", feat, beta[ctx[ix]])
        return t.gather(mu, cells, v), t.gather(per, cells, v)

    response, score = values(ids, j)
    w = post.ravel()
    cur = score @ w
    choice = m.best(cur.T)
    out = [0, 0, 0]
    if len(ids) < 2 or not len(future):
        return choice, out, None
    var = ((response**2) @ w - (response @ w) ** 2).max(1)
    i = int(m.best(var))
    var[i] = -np.inf
    k = int(m.best(var))
    future_score = values(future, j + 1)[1]
    pair, alone = gains(w, response[i], response[k], future_score, direct)
    current = cur[i, :, None] + cur[k, None, :]

    def select(v):
        return divmod(int(m.best((current + v).ravel())), 3)

    candidate = select(pair)
    additive = select(alone)
    pick = {"plan": candidate, "add": additive, "now": select(0.0)}[arm]
    choice[i], choice[k] = pick
    out = [
        1,
        int(candidate != additive),
        int(alone[candidate] <= 1e-12 < pair[candidate]),
    ]
    return choice, out, (pair, alone, i, k)


def decision(public, hist, events, mem, j, beta, arm):
    pos, neg, _, ctx, live, _ = public
    ids = X[APPLY & live & (WAVE == j)]
    post = d.adjust(mem.mass(), 0.5)
    ref = d.expanded(m.replay(hist, events), 0.5)
    close(post, ref)
    a, x, detail = plan(public, ids, post, j, beta, arm, False)
    b, y, check = plan(public, ids, ref, j, beta, arm, True)
    np.testing.assert_array_equal(a, b)
    assert x == y
    if detail is not None:
        assert detail[2:] == check[2:]
        close(detail[0], check[0])
        close(detail[1], check[1])
    mom = m.moments(post, j)
    row = m.channels(pos, neg, ctx, mom)
    alt = m.explicit(pos, neg, ctx, ref, j)
    for u, v in zip(row, alt, strict=True):
        close(u, v)
    return ids, a, row, alt, x, mom[1]


def validate(seed, k, model, moving, beta):
    with patch.object(t, "decision", decision):
        reports = {n: t.execute(seed, k, model, moving, beta, n) for n in MODES}
    main, act, y, gap, changes, _, edits = reports["plan"]
    pred = {n: v[0]["value"] for n, v in reports.items()}
    pred.update(
        plan_direct=main["value_direct"],
        zero=main["zero"],
        opposite=main["opposite"],
        action=main["standard"],
        nowBase=reports["now"][0]["standard"],
    )
    scores = {n: m.compare(pred["plan"], p, m.masks(gap)) for n, p in pred.items()}
    choices = {}
    grade = {}
    for name, (_, take, observed, public, _, flags, _) in reports.items():
        same = act == take
        np.testing.assert_array_equal(act < 3, take < 3)
        np.testing.assert_array_equal(y[same], observed[same])
        np.testing.assert_array_equal(public, gap)
        choices[name] = int((~same).sum())
        grade[name] = flags
    return {
        "moving": moving,
        "k": k,
        "eligible": [int(u.sum()) for u in m.masks(gap)[1:]],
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
        t.collect(seed + off + 100 * k, k, model, off >= 70)
        for off in (60, 65, 70, 75)
        for k, model in enumerate(models)
    ]
    trained, audit = t.train(blocks)
    rows = [
        validate(seed + off + 100 * k, k, model, off == 95, trained["plan"])
        for off in (90, 95)
        for k, model in enumerate(models)
    ]
    return {"learn": audit, "rows": rows}


def study(seeds):
    return {"batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
