"""Learn a relation transition from observed interventions, retaining every incident."""

import json
from typing import NamedTuple

import numpy as np
from rtm_repair_memodaydory_rimeheron import (
    Params,
    Tool,
    answer,
    bits,
    hits,
    likelihood,
    update,
)

SEEDS = range(150301001, 150301005)
CASES = (
    Params(),
    Params(0.04, 0.80, 0.12, 0.18),
    Params(delta=0.25),
    Params(delta=0.50),
    Params(delta=0.85),
)
STEPS = 6
SIZE = 32768


class Episode(NamedTuple):
    a: np.ndarray
    b: np.ndarray
    s: np.ndarray
    v: np.ndarray


class Model(NamedTuple):
    dynamics: Params
    weights: np.ndarray
    lookup: np.ndarray


def observe(t, how="active"):
    rows = []
    for i in range(STEPS):
        a, b = t.read(i)
        s = {"active": ~b, "passive": b, "random": t.coins[i]}[how]
        rows.append(Episode(a, b, s, t.do(i, s)))
    return tuple(rows)


def estimate(rows):
    # In disagreement the copying branch has zero likelihood.
    mismatch = np.stack([r.a != r.b for r in rows])
    followed = np.stack([r.s == r.v for r in rows])
    if any(np.any(r.s == r.b) for r in rows):
        raise ValueError("active training required")
    if not np.any(mismatch):
        raise ValueError("need discordant training observations")
    e = float(np.clip(followed[mismatch].mean(), 0.001, 0.499))
    z = (followed.astype(float) - e) / (1 - 2 * e)
    mean = float(np.clip(z.mean(), 0.001, 0.999))
    c = z - mean
    c1, c2 = [float((c[k:] * c[:-k]).mean()) for k in (1, 2)]
    if c1 <= 0 or c2 <= 0:
        return Params(mean, mean, 0.5, e)
    scale = min(c1 / np.sqrt(c2), mean - 0.001, 0.999 - mean)
    return Params(
        float(mean - scale), float(mean + scale), float((1 - min(1, c2 / c1)) / 2), e
    )


def index(a, b):
    return a.astype(np.int32) * 2 + b


def code(rows):
    v = 0
    for a, b, s, r in rows[-3:]:
        v = v * 5 + np.where(a != b, 4, 2 * a + (s == r))
    return v


def features(rows):
    return np.column_stack(
        [np.ones(rows[0].a.size)]
        + [
            z.ravel()
            for a, b, s, r in rows
            for z in (a, b, a == b, s == r, (s == r) & (a == b))
        ]
    ).astype(float)


def fit(seed, n=SIZE, case=CASES[0]):
    t = Tool(np.random.default_rng(seed + 10000), (n, 2), case, STEPS)
    rows = observe(t)
    p = estimate(rows)
    a, b = t.read(STEPS)
    groups = index(a, b)
    # Only this supervised control and the count table see the training answer.
    y = t.truth[STEPS]
    x = features(rows)
    q = answer((p.low + p.high) / 2, a, b)
    w = []
    for j in range(4):
        m = groups == j
        z = x[m.ravel()]
        w.append(np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - q)[m]))
    ix = groups * 125 + code(rows)
    counts = np.bincount(ix.ravel(), minlength=500)
    good = np.bincount(ix.ravel(), weights=y.ravel().astype(float), minlength=500)
    prior = np.repeat(
        answer(
            (p.low + p.high) / 2,
            np.array([0, 0, 1, 1], bool),
            np.array([0, 1, 0, 1], bool),
        ),
        125,
    )
    return Model(p, np.stack(w), (good + 20 * prior) / (counts + 20))


def residual(model, rows, a, b):
    q = answer(sum(model.dynamics[:2]) / 2, a, b)
    h = features(rows) @ model.weights.T
    return np.clip(q + h[np.arange(q.size), index(a, b).ravel()].reshape(q.shape), 0, 1)


def layer(state, record, p):
    # Two latent channels retain a predictive belief, not the generator's regime.
    L, T = likelihood(*record, p.error)
    evidence = np.stack([r * L + (1 - r) * T for r in p[:2]])
    post = state * evidence
    post /= post.sum(axis=0)
    return (1 - p.delta) * post + p.delta * post[::-1]


def start(shape):
    return np.full((2, *shape), 0.5)


def forward(rows, p, state=None):
    if state is None:
        state = start(rows[0].a.shape)
    for row in rows:
        state = layer(state, row, p)
    return state


def project(state, p):
    return state[0] * p.low + state[1] * p.high


def direct(rows, p):
    w = 0.5
    for r in rows:
        w = update(w, *likelihood(*r, p.error), p)
    return p.low + (p.high - p.low) * w


def compact(rows, p, pi=None):
    mu = (p.low + p.high) / 2
    rad = (p.high - p.low) / 2
    if pi is None:
        pi = mu
    for row in rows:
        L, T = likelihood(*row, p.error)
        x = pi - mu
        pi = mu + (1 - 2 * p.delta) * (
            x + (rad**2 - x * x) * (L - T) / (pi * L + (1 - pi) * T)
        )
    return pi


def change(right, other):
    return [
        [int((a & ~b).sum()), int((~a & b).sum())]
        for a, b in zip([*right.T, right.all(1)], [*other.T, other.all(1)])
    ]


def evaluate(q, truth, candidate, kinds):
    good = bits(q) == truth
    score = hits(good)
    by = []
    for part in kinds:
        by.append(
            [
                int(part.sum()),
                int((part & candidate.all(1) & ~good.all(1)).sum()),
                int((part & ~candidate.all(1) & good.all(1)).sum()),
            ]
        )
    return {
        "hits": score,
        "brier": float(np.mean((q - truth) ** 2)),
        "sign": 2 * int((~good).sum()),
        "change": change(candidate, good),
        "groups": by,
    }


def edit(rows, p, a, b):
    original = forward(rows, p)
    revised = (rows[0]._replace(v=~rows[0].v),) + rows[1:]
    fixed = forward(revised, p)

    def result(s):
        return answer(project(s, p), a, b)

    for log, target in ((revised, fixed), (rows, original), (revised, fixed)):
        state = forward(log, p)
        np.testing.assert_array_equal(state, target)
        np.testing.assert_array_equal(result(state), result(target))
        np.testing.assert_allclose(
            project(state, p), compact(log, p), rtol=0, atol=2.0e-13
        )
    return [
        int(np.sum(abs(original[1] - fixed[1]) > 1.0e-12)),
        int(np.sum(bits(result(original)) != bits(result(fixed)))),
    ]


def strata(t):
    switches = (t.groups[-2] != t.groups[-1]).sum(1)
    return [switches == k for k in range(3)]


def agreement_rate(rows, a, b):
    fraction = np.clip(1 - np.mean([r.a != r.b for r in rows], axis=0) * 32 / 15, 0, 1)
    # If observations differ, only the independent branch survives, also in the limit.
    return np.where(a == b, fraction, 0.0)


def trial(seed, case, model, n=SIZE):
    t = Tool(np.random.default_rng(seed), (n, 2), case, STEPS)
    p = model.dynamics
    rows, passive, random = [observe(t, k) for k in ("active", "passive", "random")]
    assert t.calls == 6 * n * STEPS
    a, b = t.read(STEPS)
    state = forward(rows, p)
    pi = project(state, p)
    ignored = tuple(r._replace(s=r.b) for r in rows)
    mu = (p.low + p.high) / 2
    inputs = {
        "memory": pi,
        "external": direct(rows, p),
        "scalar": compact(rows, p),
        "oracle": direct(rows, case),
        "oracle_passive": direct(passive, case),
        "passive": direct(passive, p),
        "random": direct(random, p),
        "ignored": direct(ignored, p),
        "last": direct(rows[-1:], p),
        "invert": project(state[::-1], p),
        "removed": mu,
        "constant": 0.5,
        "independent": 0.0,
        "agreement": agreement_rate(rows, a, b),
    }
    for k in ("external", "scalar"):
        np.testing.assert_allclose(inputs[k], pi, atol=2.0e-13, rtol=0)
    np.testing.assert_allclose(
        inputs["ignored"], inputs["passive"], atol=2.0e-13, rtol=0
    )
    preds = {k: answer(v, a, b) for k, v in inputs.items()}
    preds["residual"] = residual(model, rows, a, b)
    preds["table"] = model.lookup[index(a, b) * 125 + code(rows)]
    assert all(np.isfinite(q).all() for q in preds.values())
    for k in ("external", "scalar"):
        np.testing.assert_array_equal(bits(preds[k]), bits(preds["memory"]))
    # Truth and switch type are confined to the scorer.
    truth = t.truth[STEPS]
    candidate = bits(preds["memory"]) == truth
    parts = strata(t)
    scores = {k: evaluate(q, truth, candidate, parts) for k, q in preds.items()}
    return {
        "scores": scores,
        "calls": t.calls,
        "edit": edit(rows, p, a, b),
        "ports": [int(t.swap), *map(int, t.flip)],
    }


def study(seeds):
    out = []
    for seed in seeds:
        m = fit(seed)
        out.append(
            {
                "parameters": m.dynamics,
                "rows": [trial(seed + 100 * j, p, m) for j, p in enumerate(CASES)],
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
