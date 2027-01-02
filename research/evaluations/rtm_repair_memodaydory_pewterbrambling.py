"""Integrate terminal responses and predictions after locking the policy."""

import json

import numpy as np
import rtm_repair_memodaydory_copperbayrail as b
from rtm_repair_memodaydory_copperbayrail import a, c, e
from rtm_repair_memodaydory_rimeheron import update

SEEDS = range(151501001, 151501005)


def truth_filter(log, p):
    w = 0.5
    for s in log:
        ix = np.arange(len(s.a)), s.selected
        L = (104.0 - 16 * s.a) * (s.a == s.b)
        T = np.where(s.a == s.b, 59.0 - 16 * s.a, 45.0)
        agrees = s.reply == s.b[ix]
        L[ix] *= np.where(agrees, p.error, 1 - p.error)
        T[ix] *= np.where(agrees, 1 - p.error, p.error)
        w = update(w, L, T, p)
    return w


def oracle(log, obs, p):
    # A known-parameter evaluator is never passed to a query rule.
    w = truth_filter(log, p)
    r = p.low + (p.high - p.low) * w
    L = np.array([104, 88, 0])[obs]
    T = np.array([59, 43, 45])[obs]
    follow = (r * L * (1 - p.error) + (1 - r) * T * p.error) / (r * L + (1 - r) * T)

    def next_rate(l, t):
        return p.low + (p.high - p.low) * update(w, l, t, p)

    return (
        follow,
        next_rate(L, T),
        next_rate(L * p.error, T * (1 - p.error)),
        next_rate(L * (1 - p.error), T * p.error),
    )


def action_rates(m, n, k, style):
    if style == "own":
        return m > 0, m > 0, n > 0, n > 0, 2 * (m > 0) + (n > 0)
    split = style == "marginal"
    return tuple(
        a.classify(m, n, k, i, j, split)
        for i, j in [(3, 0), (3, 1), (0, 3), (1, 3), (3, 3)]
    )


def expectation(model, actual, style="joint"):
    # Always predicting zero earns 2/3 per axis. Only 11 can change an axis.
    m, n, k = a.contrasts(*actual)
    u, v, w, h, j = action_rates(*a.contrasts(*model), style)
    u = u > 0
    v = v > 0
    w = w > 0
    h = h > 0
    x = u * (80 * m - 3 * k) + 2 * v * (24 * m + 3 * k) + (j >= 2) * (64 * m - 3 * k)
    y = (
        w * (80 * n - 3 * k)
        + 2 * h * (24 * n + 3 * k)
        + (j % 2 == 1) * (64 * n - 3 * k)
    )
    both = (
        u * (64 * m - 2 * k)
        + 2 * v * (16 * m + 2 * k)
        + w * (64 * n - 2 * k)
        + 2 * h * (16 * n + 2 * k)
    )
    both += (
        (j == 1) * (32 * n - 2 * k)
        + (j == 2) * (32 * m - 2 * k)
        + (j == 3) * (32 * (m + n) - 3 * k)
    )
    return np.stack([x, y, both], axis=1) / 192**2 + np.array([2 / 3, 2 / 3, 4 / 9])


def enumerate_scores(model, actual, style):
    mass = a.expand(a.mass(*actual)) / 192**2
    view = a.expand(a.mass(*model))
    if style == "own":
        x, y, _ = model
        votes = np.stack(
            [
                2 * ((i == 3) & (x < 7 / 15)) + ((j == 3) & (y < 7 / 15))
                for i in range(4)
                for j in range(4)
            ],
            axis=1,
        )
    else:
        votes = a.separate(view) if style == "marginal" else a.best(view)
    delta = votes[..., None] ^ np.arange(4)
    return np.column_stack(
        [
            np.sum(mass * mask, axis=(1, 2))
            for mask in (delta < 2, delta % 2 == 0, delta == 0)
        ]
    )


def integrate(log, obs, end, case):
    prob, unasked, neg, pos = oracle(log, obs, case)
    len(obs)
    results = []
    error = 0.0
    for idx in range(2):
        scores = {}
        for weight, rates, branch in (
            (1 - prob[:, idx], neg, end[1]),
            (prob[:, idx], pos, end[2]),
        ):
            v = end[0].copy()
            v[:, idx] = branch[:, idx]
            truth = unasked.copy()
            truth[:, idx] = rates[:, idx]
            x, y = truth.T
            ref = x, y, x * y
            mixture = b.normalized(v)
            for name, model, style in (
                ("joint", mixture, "joint"),
                ("own", mixture, "own"),
                ("marginal", mixture, "marginal"),
                ("independent", b.normalized(v, 0.0), "own"),
                ("oracle", ref, "own"),
            ):
                measure = expectation(model, ref, style)
                literal = enumerate_scores(
                    [t[:48] for t in model], [t[:48] for t in ref], style
                )
                error = max(error, float(abs(literal - measure[:48]).max()))
                scores[name] = scores.get(name, 0) + measure * weight[:, None]
            # All feasible policies are bounded above for each fixed intervention.
        for v0 in scores.values():
            assert np.all(v0 <= scores["oracle"] + 2.0e-13)
        results.append(scores)
    assert error <= 2.0e-13
    return {k: np.stack([t[k] for t in results], axis=1) for k in results[0]}, error


def summarize(rows, reference):
    out = {}
    for key, score in rows.items():
        d = reference - score
        out[key] = [
            score.sum(0).tolist(),
            d.sum(0).tolist(),
            (d * d).sum(0).tolist(),
            int(np.sum(d[:, 2] > 1.0e-13)),
            int(np.sum(d[:, 2] < -1.0e-13)),
        ]
    return out


def trial(seed, case, p, plan, n=b.N):
    t = b.Tool(np.random.default_rng(seed), (n, 2), case, 6)
    log, x = b.prefix(t, plan)
    policy, tie, g = b.options(t, plan, x, p, False)
    obs = c.symbol(*t.read(5))
    end = b.ending(plan, x, obs, p)
    locked = {key: q.copy() for key, q in policy.items()}
    # The terminal incident itself is unused. Integrate it only in the evaluator.
    result, error = integrate(log, obs, end, case)

    def pick(choice, key="joint"):
        return result[key][np.arange(n), choice]

    ref = {k: pick(v) for k, v in locked.items()}
    for k, j in [("baseline", "variance"), ("own", "memory")]:
        ref[k] = pick(locked[j], "own")
    ref["local"] = pick(locked["independent"], "independent")
    ref["marginal"] = pick(locked["memory"], "marginal")
    ref["oracle_same"] = pick(locked["memory"], "oracle")
    ref["oracle_var"] = pick(locked["variance"], "oracle")
    ref["oracle_best"] = pick(result["oracle"][:, :, 2].argmax(1), "oracle")
    diff = ref["memory"][:, 2] - ref["variance"][:, 2]
    model = g.max(1) - g[np.arange(n), locked["variance"]]
    assert np.all(model >= -1.0e-13)
    change = locked["memory"] != locked["variance"]
    return {
        "scores": summarize(ref, ref["memory"]),
        "error": error,
        "check": [
            int(change.sum()),
            int((tie & change).sum()),
            float(model.sum()),
            float(diff[tie].sum()),
            float(diff[~tie].sum()),
        ],
    }


def study(seeds):
    out = []
    for s in seeds:
        p, _ = b.train(s, False)
        plan = e.build(p)
        out.append(
            {
                "parameters": p,
                "rows": [
                    trial(s + 100 * j, case, p, plan) for j, case in enumerate(b.CASES)
                ],
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
