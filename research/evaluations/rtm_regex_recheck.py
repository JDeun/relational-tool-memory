"""R5785. Freeze verification decisions and both possible continuation policies."""

import numpy as np
import rtm_regex_conflict as conflict
from rtm_carry_online_budget_confirmation_source_frontier import store_results

m = conflict.score.m
pred = conflict.score.pred
data = m.data
REG = "a0ed38afdd1bcb6c037460e6227a0e4951e7d496"
DEST = conflict.DEST.with_name("rtm-autoresearch-5785-regex-rechecks.json")
ARMS = ("prefix", "joint", "known49", "hmm")
WEIGHTS = ("estimated", "equal")
RULES = ("skip", "always", "selective")
KEYS = (
    "run",
    "registration",
    "tool",
    "source",
    "arms",
    "seeds",
    "weights",
    "rules",
    "horizons",
    "fee",
)


def question(j):
    pattern, text = pred.regex.probe(j, True)
    return (
        pattern.replace("Orchid", "Planet"),
        text.replace("Orchid", "Planet")
        .replace("orchid", "planet")
        .replace("previous", "prefix"),
    )


def prepare(codes):
    rng = np.random.default_rng(578501)
    x = data.observe(rng, m.new_schedule(rng, m.N)[:, :31], codes)
    prior = rng.integers(8, size=len(x))
    other = (prior + rng.integers(1, 8, size=len(x))) % 8
    order = rng.permutation(len(x))
    reports = np.column_stack([other, prior])[order]
    signatures = codes[reports]
    differing = signatures[:, 0] != signatures[:, 1]
    assert differing.any(axis=-1).all()
    query = differing.argmax(axis=1)
    expected = signatures[np.arange(len(x)), :, query]
    return x[order], reports, query, expected


def branch_prob(weight, match, future):
    # Report 0 means changed, report 1 means retained. Integrate over latent paths.
    p = weight @ match
    q0 = (weight @ ((1 - match) * future)) / (1 - p)
    q1 = (weight @ (match * future)) / p
    values = np.stack([p, q0, q1], axis=-1)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ArithmeticError("Invalid conditional")
    np.testing.assert_allclose(
        (1 - p) * q0 + p * q1, weight @ future, rtol=0, atol=1e-12
    )
    return values


def component(bits, theta, mix):
    w = m.responsibilities(bits, theta[:, :31], mix)
    return branch_prob(w, theta[:, 31], theta[:, 32])


def estimates(x, v):
    bits = x[:, :, 8].astype(float)
    paths, _, pi = m.limits.catalogue()
    known = component(bits, paths, pi)
    prob = np.full((len(x), 3), 1 / 3)
    for bit in bits.T:
        prob *= np.where(bit[:, None], data.RATES, 1 - data.RATES)
        prob = (prob / prob.sum(axis=1, keepdims=True)) @ data.T
    markov = branch_prob(prob, data.RATES, data.T @ data.RATES)
    result = []
    for theta, mix in zip(v["component"], v["mixture"], strict=True):
        result.append(
            np.stack(
                [
                    component(bits, theta[1], mix[1]),
                    component(bits, theta[0], mix[0]),
                    known,
                    markov,
                ]
            )
        )
    return np.stack(result)


def plan(est, cost):
    w, p0, p1 = np.moveaxis(est, -1, 0)
    prior = np.stack([w, np.full_like(w, 0.5)], axis=2)
    p0 = p0[:, :, None, :]
    p1 = p1[:, :, None, :]
    combined = (1 - prior) * p0 + prior * p1
    difference = conflict.risk(combined, cost) - (
        (1 - prior) * conflict.risk(p0, cost) + prior * conflict.risk(p1, cost)
    )
    assert difference.min() >= -1e-12
    value = difference[..., None, :] * np.array(conflict.HORIZONS)[:, None]
    checks = np.stack(
        [
            np.zeros_like(value, bool),
            np.ones_like(value, bool),
            value > conflict.FEE + 1e-12,
        ],
        axis=4,
    )
    skip = data.select(combined, cost)
    checked = data.select(est[..., 1:3], cost)
    following = np.where(
        checks[..., None],
        checked[:, :, None, None, None, :, :],
        skip[:, :, :, None, None, :, None],
    )
    return {
        "gain": difference,
        "verify": checks,
        "following": following.astype(np.int8),
        "prior": prior,
    }


def report():
    tool = data.base.pred.locked(pred.regex.DEST, pred.TOOL)
    v = data.base.pred.locked(m.DEST, pred.source.HASH)
    x, reports, query, expected = prepare(tool["old"])
    rates = estimates(x, v)
    costs = pred.costs(tool)
    actions = plan(rates, costs)
    prev = data.base.pred.locked(pred.DEST, conflict.score.SHA)
    assert not m.exp.unique_rows(x) & m.exp.unique_rows(prev["x"][:, :31])
    assert len(m.exp.unique_rows(x)) == 2048
    return (
        {
            "run": 5785,
            "registration": REG,
            "tool": pred.TOOL,
            "source": pred.source.HASH,
            "arms": ARMS,
            "seeds": m.SEEDS,
            "weights": WEIGHTS,
            "rules": RULES,
            "horizons": conflict.HORIZONS,
            "fee": conflict.FEE,
            "historyCalls": 0,
            "counts": actions["verify"][:, 0, 0, :, 2, :].sum(-1).tolist(),
            "axes": "estimates=seed,arm,history,[p match,p next if changed,p next if matched]; verify=seed,arm,weight,horizon,rule,history; following=verify axes then changed/matched",
        },
        {
            **actions,
            "estimates": rates,
            "x": x,
            "reports": reports,
            "query": query,
            "expected": expected,
            "questions": np.array([question(i) for i in range(4)]),
            "policyCosts": costs,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
