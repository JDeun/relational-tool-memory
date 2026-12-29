"""Train a conditional first-layer operator, a postactivation residual and a logit control."""

import json

import numpy as np
import rtm_repair_memodaydory_pinecrownchat as q

SEEDS = range(157601001, 157601005)
O = np.eye(4)
NAMES = ("memory", "adapter", "output")


def inputs(x, general=False):
    return np.column_stack(
        (
            O[x.left],
            O[x.right],
            x.mode,
            np.full(len(x.left), general),
            np.ones(len(x.left)),
        )
    ), O[x.left] - O[x.right]


def softmax(z):
    a = np.exp(z - z.max(1, keepdims=True))
    return a / a.sum(1, keepdims=True)


def hidden(base, x, r, V, kind):
    W, U, C = base
    h, d = inputs(x)
    z = h @ W
    if kind == "direct":
        z = z + r[:, None] * (V[x.left] - V[x.right])
    else:
        z = z + r[:, None] * (d @ V)
    a = np.maximum(0, z)
    return softmax(np.maximum(0, a @ U) @ C), np.any((z > 0) != ((h @ W) > 0), axis=1)


def forward(base, h, d, r, V, kind):
    W, U, C = base
    z = h @ W
    value = r[:, None] * (d @ V)
    if kind == "memory":
        z = z + value
    a = np.maximum(z, 0)
    if kind == "adapter":
        a = a + value
    t = a @ U
    g = np.maximum(t, 0)
    if kind == "output":
        g = g + value
    return softmax(g @ C), (z, a, t, g)


def backward(base, h, d, r, p, y, cache, kind):
    _W, U, C = base
    z, a, t, g = cache
    loss = (p - O[y]) / len(y)
    out = loss @ C.T
    upper = out * (t > 0)
    mid = upper @ U.T
    lower = mid * (z > 0)
    if kind == "base":
        return [h.T @ lower, a.T @ upper, g.T @ loss]
    signal = {"output": out, "adapter": mid, "memory": lower}[kind]
    return [d.T @ (r[:, None] * signal)]


def optimize(params, rows, gradient, lr):
    mean = [np.zeros_like(k) for k in params]
    second = [np.zeros_like(k) for k in params]
    for step, idx in enumerate(rows, 1):
        for i, g in enumerate(gradient(idx)):
            mean[i] = 0.9 * mean[i] + 0.1 * g
            second[i] = 0.999 * second[i] + 0.001 * g * g
            params[i] -= (
                lr
                * (mean[i] / (1 - 0.9**step))
                / (np.sqrt(second[i] / (1 - 0.999**step)) + 1.0e-8)
            )
    assert all(np.isfinite(p).all() for p in params)


def general(left, mode, test):
    # Cover all classes. Use one disjoint set of symbol pairs for the holdout.
    offset = np.full_like(left, 3) if test else np.arange(len(left)) % 3
    right = (offset.astype(int) - left.astype(int)) % 4
    target = q.Target(mode, left, right, False)
    return target, np.where(mode, right, left)


def train(seed, arms=NAMES, n=8192, steps=(256, 192)):
    model = q.fit(seed)
    world = q.World(seed + 20000, n, 0)
    rng = np.random.default_rng(seed + 30000)
    x = world.x
    log = world.record()
    assert world.calls == 16 * n
    r = q.margin(model, log, x)
    h, d = inputs(x)
    neutral = np.zeros_like(r)
    gen, gy = general(rng.integers(4, size=2 * n), rng.integers(2, size=2 * n), False)
    hh = np.vstack([h, inputs(gen, True)[0]])
    y = np.concatenate([world.answer, gy])
    base = [
        rng.standard_normal((rows, cols)) * np.sqrt(2 / rows)
        for rows, cols in [(11, 32), (32, 32), (32, 4)]
    ]
    init = np.zeros((4, 32))

    def fit_base(i):
        p, cache = forward(base, hh[i], d[: len(i)], neutral[: len(i)], init, "base")
        return backward(
            base, hh[i], d[: len(i)], neutral[: len(i)], p, y[i], cache, "base"
        )

    optimize(base, rng.integers(len(y), size=(steps[0], 256)), fit_base, 0.008)
    rows = rng.integers(len(h), size=(steps[1], 256))
    trained = {}

    def learn(arm):
        V = init.copy()

        def grad(i):
            p, cache = forward(base, h[i], d[i], r[i], V, arm)
            return backward(base, h[i], d[i], r[i], p, world.answer[i], cache, arm)

        optimize([V], rows, grad, 0.02)
        return V

    for arm in arms:
        trained[arm] = learn(arm)
    return model, base, trained


def trial(seed, k, trained, n=2048):
    model, base, ops = trained
    world = q.World(seed, n, k)
    x = world.x
    h, d = inputs(x)
    log = world.record()
    r = q.margin(model, log, x)
    V = ops["memory"]
    pred = {}
    probs = {}

    def record(key, p):
        probs[key] = p
        pred[key] = p.argmax(1)

    for key in NAMES:
        record(key, forward(base, h, d, r, ops[key], key)[0])
    direct, changed = hidden(base, x, r, V, "direct")
    record("direct", direct)
    error = float(abs(direct - probs["memory"]).max())
    assert error < 2.0e-12
    np.testing.assert_array_equal(pred["direct"], pred["memory"])
    pred["rule"] = q.choose(x, r)
    for key, s in {
        "base": np.zeros_like(r),
        "invert": -r,
        "passive": q.margin(model, world.record("passive"), x),
        "random": q.margin(model, world.record("random"), x),
    }.items():
        record(key, forward(base, h, d, s, V, "memory")[0])
    assert world.calls == 48 * n
    np.testing.assert_array_equal(probs["base"], probs["passive"])
    gen, y = general(x.left, x.mode, True)
    gh, gd = inputs(gen, True)
    ref = forward(base, gh, gd, 0 * r, V, "base")[0]
    forced = {}
    for arm in NAMES:
        safe = forward(base, gh, gd, 0 * r, ops[arm], arm)[0]
        np.testing.assert_array_equal(ref, safe)
        mis = forward(base, gh, gd, r, ops[arm], arm)[0].argmax(1)
        forced[arm] = q.score(y, ref.argmax(1), mis)
    scores = {key: q.score(world.answer, pred["memory"], v) for key, v in pred.items()}
    return {
        "scores": scores,
        "error": error,
        "forced": forced,
        "general": q.hits(ref.argmax(1) == y),
        "changes": [
            int(changed.sum()),
            int((pred["base"] != pred["memory"]).sum()),
            int(np.count_nonzero(r * (x.left != x.right))),
        ],
        "loss": {
            key: float(-np.log(p[np.arange(2 * n), world.answer]).mean())
            for key, p in probs.items()
        },
    }


def batch(seed):
    trained = train(seed)
    return [trained[0], [trial(seed + 100 * k, k, trained) for k in q.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
