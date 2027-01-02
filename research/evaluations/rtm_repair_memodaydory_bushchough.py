"""A learned 16-state filter. No true device states or simulator rates enter training."""

import json

import numpy as np
import rtm_repair_memodaydory_emberprion as a

l, r, c = a.l, a.r, a.c
SEEDS = range(71701001, 71701007)
BITS = (np.arange(16)[:, None] >> np.arange(4)) & 1
COUNT = BITS.sum(1)
DIST = COUNT[np.arange(16)[:, None] ^ np.arange(16)]
SIZE = np.bincount(COUNT)


def norm(p):
    return p / p.sum(-1, keepdims=True)


def symbols(ev):
    n, d, k = ev.transpose(3, 0, 1, 2)
    code = np.where(
        d < 0.005,
        0,
        1 + np.digitize(n / np.sqrt(np.maximum(d, 1.0e-12)), [-0.5, 0, 0.5]),
    )
    return code + k.astype(int) * 5


def initialize():
    p = 0.2**COUNT * 0.8 ** (4 - COUNT)
    t = np.array([0.66, 0.17, 0.04, 0.04, 0.09]) / SIZE
    obs = norm(np.array([[2, 1, 2, 3, 4], [2, 4, 3, 2, 1]], float))
    return p, t[DIST], np.tile(obs[:, None, :], (1, 2, 1))


def forward(params, k):
    p, t, obs = params
    a = obs.reshape(2, 10).T[k]
    like = np.prod(
        np.where(BITS[None, None] == 1, a[:, :, None, :, 1], a[:, :, None, :, 0]),
        axis=3,
    )
    filt = []
    current = p
    for x in like.transpose(1, 0, 2):
        current = norm(current * x)
        filt.append(current)
        current = current @ t
    return like, np.stack(filt, 1), current


def improve(params, k):
    _, trans, _ = params
    likelihood, alpha, forecast = forward(params, k)
    assert np.allclose(forecast.sum(1), 1)
    gamma = np.empty_like(alpha)
    beta = np.ones_like(forecast)
    count = np.zeros((16, 16))
    for i in reversed(range(k.shape[1])):
        gamma[:, i] = norm(alpha[:, i] * beta)
        if i:
            post = likelihood[:, i] * beta
            weight = post @ trans.T
            den = (alpha[:, i - 1] * weight).sum(1, keepdims=True)
            count += trans * ((alpha[:, i - 1] / den).T @ post)
            beta = norm(weight)
    assert np.isclose(count.sum(), len(k) * (k.shape[1] - 1))
    init = norm(np.bincount(COUNT, weights=gamma[:, 0].sum(0)) + 0.25) / SIZE
    band = norm(np.bincount(DIST.ravel(), weights=count.ravel()) + 0.25) / SIZE
    marg = gamma @ BITS
    obs = np.stack(
        [
            np.bincount(k.ravel(), weights=v.ravel(), minlength=10)
            for v in (1 - marg, marg)
        ]
    )
    return init[COUNT], band[DIST], norm(obs.reshape(2, 2, 5) + 0.25)


def features(params, ev):
    k = symbols(ev)
    p, t, obs = params
    now = forward(params, k)[2] @ BITS
    q = p @ BITS
    rate = t[0] @ BITS
    for b in k.transpose(1, 0, 2):
        like = obs.reshape(2, 10).T[b]
        post = q * like[:, :, 1]
        q = post / (post + (1 - q) * like[:, :, 0])
        q = rate + (1 - 2 * rate) * q

    def col(x):
        return np.column_stack((np.ones(x.size), x.ravel()))

    return {
        "bayes": col(now),
        "isolated": col(q),
        "duo": a.quadratic(np.column_stack((now.ravel(), q.ravel()))),
    }


def learn(data, key):
    e, h, v = data
    n, u = a.target(h, v, key)
    k = symbols(e)
    params = initialize()
    for _ in range(8):
        params = improve(params, k)
    return params, {name: a.ridge(x, n, u) for name, x in features(params, e).items()}


def extra(data, model):
    e, h, v = data
    params, weights = model
    return {
        k: c.norm(h + v * (x @ weights[k])[:, None])
        for k, x in features(params, e).items()
    }


def train(rng):
    core, data, key = a.train(rng)
    return (*core, learn(data, key)), data, key


def predict(model, data):
    _, base, trained = model
    return {**a.predict(data, base), **extra(data, trained)}


def trial(seed):
    rng = np.random.default_rng(seed)
    model, _, _ = train(rng)
    m = model[0]
    out = []
    for mode in range(len(l.TEST)):
        b, z = l.batch(rng, 128, mode)
        out.append(a.evaluate(m, b, z, predict(model, a.data(m, b))))
    t = model[2][0][1][0]
    return {"env": out, "transition": np.bincount(COUNT, weights=t).round(8).tolist()}


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
