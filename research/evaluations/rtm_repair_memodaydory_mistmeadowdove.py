"""Estimate a symmetric joint prior from observed trajectories without regime labels."""

import json

import numpy as np
import rtm_repair_memodaydory_copperbayrail as b
from rtm_repair_memodaydory_copperbayrail import ALPHA, a, c, e

N = b.N
SEEDS = range(151701001, 151701005)
CASES = (
    *b.CASES,
    b.Params(delta=np.array([0.85, 0.05])),
    b.Params(0.08, 0.88, np.array([0.76, 0.23]), 0.16),
)
OLD = 0.5 * (np.diag(ALPHA) + np.outer(ALPHA, ALPHA))


def data(seed, plan, n=N):
    rng = np.random.default_rng(seed + 20000)
    delta = np.array(
        [[0.05, 0.05], [0.95, 0.95], [0.5, 0.5], [0.05, 0.95], [0.95, 0.05]]
    )
    row = rng.choice(5, size=n, p=(0.25, 0.25, 0.25, 0.125, 0.125))
    t = b.Tool(rng, (n, 2), b.Params(delta=delta[row]), 6)
    _log, x = c.execute(t, plan)
    assert t.calls == 6 * n
    return e.moments(plan, x)[..., :3] / ALPHA


def estimate(observed):
    L = (observed[:, 0, :, None] * observed[:, 1, None, :]).reshape(-1, 9)
    u = np.full(9, 1 / 9)
    objectives = []
    for j in range(33):
        prob = L @ u
        objectives.append(float(np.log(prob).sum() + np.log(u).sum()))
        if j == 32:
            break
        hist = (u * ((1 / prob) @ L)).reshape(3, 3)
        mass = 1 + 0.5 * (hist + hist.T)
        u = mass.ravel() / mass.sum()
    assert np.min(np.diff(objectives)) >= -1.0e-8
    return u.reshape(3, 3), objectives


def train(seed, adapter=True, n=N):
    p, w = b.train(seed, adapter)
    plan = e.build(p)
    prior, trace = estimate(data(seed, plan, n))
    return p, w, plan, prior, trace


def remove_link(prior):
    return np.outer(prior.sum(1), prior.sum(0))


def coords(x, y, prior):
    weight = prior / np.outer(ALPHA, ALPHA)
    u, v = x[..., :3] @ weight, x[..., 3:] @ weight
    w, z = y[..., :3], y[..., 3:]
    return (u * w).sum(-1), (v * w).sum(-1), (u * z).sum(-1), (v * z).sum(-1)


def normalize(v, prior):
    t, x, y, z = coords(v[:, 0], v[:, 1], prior)
    return x / t, y / t, z / t


def score(end, prior, full=False):
    both, no, yes = end
    x, y = both[:, 0], both[:, 1]
    t = coords(x, y, prior)[0]
    return np.stack(
        [
            sum(b.utility(coords(side[:, 0], y, prior), full) for side in (no, yes))
            / t,
            sum(b.utility(coords(x, side[:, 1], prior), full) for side in (no, yes))
            / t,
        ],
        axis=1,
    )


def policies(t, plan, x, p, prior, check=True):
    coin = t.coins[5][:, 0]
    obs = c.symbol(*t.read(5))
    end = b.ending(plan, x, obs, p)
    values = score(end, prior)
    out = {
        "memory": b.choose(values, coin),
        "old": b.choose(score(end, OLD), coin),
        "diagonal": b.choose(score(end, remove_link(prior)), coin),
        "variance": c.choose(plan.gain[5], x, obs, coin, "best"),
        "random": coin.astype(np.intp),
        "agree": c.choose(None, x, obs, coin, "agree"),
    }
    if check:
        reference = score(end, prior, True)
        np.testing.assert_allclose(reference, values, atol=2.0e-13, rtol=0)
        np.testing.assert_array_equal(out["memory"], b.choose(reference, coin))
        np.testing.assert_allclose(score(end, OLD), b.values(end), atol=2.0e-13, rtol=0)
    return out


def trial(seed, case, p, w, plan, prior, n=N):
    t = b.Tool(np.random.default_rng(seed), (n, 2), case, 6)
    log, x = b.prefix(t, plan)
    policy = policies(t, plan, x, p, prior)
    end = {k: c.step(t, 5, v) for k, v in policy.items()}
    assert t.calls == 11 * n
    sig = b.observe_target(t)
    pred = {}
    for name, row in end.items():
        v = e.moments(plan, 7 * x + row.digit)
        xyz = normalize(v, prior)
        pred[name] = b.decode(xyz, sig, verify=True)
        if name in ("memory", "old"):
            pred["previous" if name == "old" else "old_read"] = b.decode(
                normalize(v, OLD), sig
            )
        if name in ("memory", "diagonal"):
            pred["product" if name == "diagonal" else "product_read"] = b.decode(
                normalize(v, remove_link(prior)), sig
            )
        if name != "memory":
            continue
        i, j, z = xyz
        s = p.low + p.high
        pred["inverted"] = b.decode((s - i, s - j, s * s - s * (i + j) + z), sig)
        pred["ignored"] = b.decode(
            normalize(e.moments(plan, c.address(log + (row,), True)), prior), sig
        )
        mean = np.full(n, s / 2)
        pred["removed"] = b.solo((mean, mean, mean**2), sig)
        prob = b.residual(p, w, log + (row,), *t.read(6))
        pred["adapter"] = prob > 0.5, prob
        raw = a.best(b.observation_mass(xyz, sig))
        pred["direct"] = np.column_stack((raw >= 2, raw % 2 == 1)), pred["memory"][1]
        pred["marginal"] = b.decode(xyz, sig, True)
    truth = t.truth[-1]
    ref = pred["memory"][0] == truth
    group = b.strata(t)
    scores = {k: b.compare(v, truth, ref, group) for k, v in pred.items()}
    req = {k: int((v != policy["memory"]).sum()) for k, v in policy.items()}
    return {"scores": scores, "requests": req}


def study(seeds):
    out = []
    for s in seeds:
        p, w, plan, prior, trace = train(s)
        out.append(
            {
                "parameters": p,
                "prior": prior.tolist(),
                "objectives": trace,
                "rows": [
                    trial(s + 100 * j, case, p, w, plan, prior)
                    for j, case in enumerate(CASES)
                ],
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
