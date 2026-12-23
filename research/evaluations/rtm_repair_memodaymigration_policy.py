"""R8965. Freeze sequential decisions and posterior predictions before grading."""

from math import comb

import numpy as np
import rtm_repair_memodaymigration_data as data
from rtm_repair_memodaymigration_sql import Service
from rtm_repair_memodaymigration_tree import plan

BITS = (np.arange(256)[:, None] >> np.arange(8)) & 1
LIKELIHOOD = np.array([comb(21, 6 - k) / comb(24, 6) for k in range(4)])


def priors(history, changed):
    """Marginalize the possible common switch instead of exposing the world ID."""
    implied = (history[..., 1] == history[..., 2]).reshape(-1, 8, 8, 2)
    old = np.array([1 / 17, 0.5, 16 / 17])[implied.sum(-1)]
    mask = changed.reshape(old.shape).astype(bool)

    def joint(rate):
        p = np.where(mask, old * (1 - rate) + (1 - old) * rate, old)
        return np.where(BITS, p[..., None, :], 1 - p[..., None, :]).prod(-1)

    return (joint(0.2) + joint(0.8)) / 2, joint(0.5)


def planning(history, changed, order):
    mixed, independent = priors(history, changed)
    bits = (history[..., 1] == history[..., 2]).reshape(-1, 8, 8, 2)
    unclear = changed.reshape(bits.shape[:-1]).astype(bool) | (
        bits[..., 0] != bits[..., 1]
    )
    ranks = np.argsort(order, axis=-1)
    old = np.argsort(ranks + 8 * (~unclear), axis=-1)[..., :3]
    old_tree = np.repeat(old, [1, 2, 4], axis=-1)
    plans = [plan(mixed, mode) for mode in ("distinct", "free", "repeat")]
    plans.append(plan(independent, "free"))
    trees = np.stack([old_tree, old_tree, *(t for _, t in plans), plans[1][1]], axis=1)
    values = np.stack([v for v, _ in plans], axis=1)
    if (values[:, 1] + 1e-10 < values[:, [0, 2]].max(1)).any():
        raise ValueError("A restricted strategy surpassed the unconstrained tree")
    return trees, values


def observe(service, trees, errors):
    """Only each realized reply indexes the next action of that tree."""
    actions = np.empty((7, 8, 3), dtype=np.int64)
    observed = np.empty((7, 8, 3, 3), dtype=np.int64)
    for m, g in np.ndindex(7, 8):
        node = 0
        attempts = [0] * 8
        for t in range(3):
            a = int(trees[m, g, node])
            row = service.query(8 * g + a, attempts[a], errors[g, t])
            attempts[a] += 1
            actions[m, g, t] = a
            observed[m, g, t] = row
            node = 2 * node + 1 + int(row[1] == row[2])
    return actions, observed


def posterior(prior, actions, replies):
    """Compute 8 bit marginals for each group by summing 256 source hypotheses."""
    mass = np.array(prior, copy=True)
    differences = np.zeros(mass.shape, dtype=np.int8)
    for t in range(3):
        differences += BITS.T[actions[..., t]] != replies[..., t, None]
    mass *= LIKELIHOOD[differences]
    if (mass.sum(-1) <= 0).any():
        raise ValueError("Impossible sequence")
    return np.clip((mass @ BITS) / mass.sum(-1, keepdims=True), 0, 1)


def predict(history, changed, actions, observed):
    mixed, independent = priors(history, changed)
    implied = (history[..., 1] == history[..., 2]).reshape(-1, 8, 8, 2)
    replies = observed[..., 1] == observed[..., 2]
    out = np.zeros((*actions.shape[:-1], 8))
    out[:, :, 0] = implied[..., 0]
    for t in range(3):
        np.put_along_axis(
            out[:, :, 0],
            actions[:, :, 0, :, t, None],
            replies[:, :, 0, :, t, None],
            axis=-1,
        )
    for regime in range(3):
        for method in range(1, 7):
            joint = independent if method in (5, 6) else mixed
            out[regime, :, method] = posterior(
                joint, actions[regime, :, method], replies[regime, :, method]
            )
    return out.reshape(*actions.shape[:3], 64)


def execute(obs):
    trees, values = planning(obs["history"], obs["changed"], obs["order"])
    n = len(trees)
    actions = np.empty((3, n, 7, 8, 3), dtype=np.int64)
    observed = np.empty((*actions.shape, 3), dtype=np.int64)
    for r, w in np.ndindex(3, n):
        with Service(obs["seeds"][w], r) as db:
            actions[r, w], observed[r, w] = observe(db, trees[w], obs["corrupt"][w])
    prob = predict(obs["history"], obs["changed"], actions, observed)
    return {
        "trees": trees,
        "values": values,
        "actions": actions,
        "observed": observed,
        "prob": prob,
        "pred": (prob > 0.5 + 1e-12).astype(np.int64),
    }


def report():
    from rtm_repair_memodaymigration_audit import check

    obs = data.read(8964)
    rows = execute(obs)
    check(obs, rows)
    return {
        "run": 8965,
        "registration": data.REG,
        "sources": [data.PINS[8964]],
        "arms": data.ARMS,
        "regimes": data.REGIMES,
        "layout": "Regime x world x method x 8 policy groups x 3 actual local actions. Each SQL reply has (A,B,result). Trees in breadth-first order, expected hit counts for planners 2 to 5. Posterior and decisions flatten policies to 64. No test outcomes.",
    }, rows


if __name__ == "__main__":
    data.io.save(data.file(8965, "policy"), *report())
