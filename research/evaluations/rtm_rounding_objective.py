"""R5771. Post hoc, same evidence and budget. Only the stopping objective changes."""

from fractions import Fraction as F
from functools import cache
from itertools import combinations, product

import numpy as np
import rtm_rounding_transfer as trial
from rtm_carry_online_budget_confirmation_source_frontier import store_results

pred = trial.pred
dev = pred.dev
REG = "6e63de1363af0a8ba2aecffdc57f9b697bd1c630"
SCORE = "d5d22ad647b50e4c32590ae659d75b8313367316e41d5ef7e99c2acad31c95de"
DEST = trial.DEST.with_name("rtm-autoresearch-5771-rounding-objective.json")
RATES = (F(1, 2), F(9, 10), F(99, 100))
COLS = ("targetLoss", "causeError", "probes", "noProbe", "targetBrier")
KEYS = ("run", "registration", "previous", "arms", "rates", "columns", "fee", "budget")


def pair_distance(targets):
    return np.count_nonzero(targets[:, None] != targets[None, :], axis=2)


def variance_cost(state, w, targets, distances):
    """Unnormalized posterior risk, checked against all individual Bernoulli variances."""
    mass = sum(w[i] for i in state)
    total = sum(w[i] * w[j] * int(distances[i, j]) for i, j in combinations(state, 2))
    yes = np.array([w[i] for i in state]) @ targets[list(state)]
    if int(yes @ (mass - yes)) != total:
        raise ArithmeticError("Distance and variance disagree")
    return F(total, mass * targets.shape[1])


def policy(bits, targets, weights, objective, fee=dev.FEE):
    distances = pair_distance(targets)

    @cache
    def best(state, budget):
        mass = sum(weights[i] for i in state)
        if objective == "cause":
            risk = mass - max(weights[i] for i in state)
        elif objective == "target":
            risk = variance_cost(state, weights, targets, distances)
        else:
            raise ValueError("Invalid objective")
        winner = (risk, 0, -1)
        if budget and risk > fee * mass:
            for j in range(bits.shape[1]):
                a = tuple(i for i in state if bits[i, j] == 0)
                b = tuple(i for i in state if bits[i, j] == 1)
                if not a or not b:
                    continue
                x, y = best(a, budget - 1), best(b, budget - 1)
                winner = min(winner, (fee * mass + x[0] + y[0], mass + x[1] + y[1], j))
        return winner

    return best


def plan_all():
    table = pred.locked(dev.DEST, pred.BASE)
    bits = table["bits"]
    targets = bits[:, [pred.equivalent(*s) for s in pred.SPEC]]
    past_codes = bits[:, table["fixed"]]
    pairs = np.asarray(list(product(range(8), repeat=2)))
    histories = past_codes[pairs[:, 0]]
    decode = {tuple(code): i for i, code in enumerate(past_codes)}
    assert len(decode) == 8
    arms = ("cause", "target")
    queries = np.full((3, 2, 64, 3), -1)
    replies = queries.copy()
    posterior = np.zeros((3, 2, 64, 8))
    risks = np.zeros((3, 2, 8))
    for a, rate in enumerate(RATES):
        odds = int(7 * rate / (1 - rate))
        assert F(odds, 7 + odds) == rate
        for b, objective in enumerate(arms):
            for code, old in decode.items():
                weights = tuple(odds if i == old else 1 for i in range(8))
                choose = policy(bits, targets, weights, objective)
                risks[a, b, old] = choose(tuple(range(8)), 3)[0] / sum(weights)
                for k in np.flatnonzero((histories == code).all(axis=1)):
                    state = tuple(range(8))
                    for step in range(3):
                        j = choose(state, 3 - step)[2]
                        if j < 0:
                            break
                        reply = bits[pairs[k, 1], j]
                        queries[a, b, k, step] = j
                        replies[a, b, k, step] = reply
                        state = tuple(i for i in state if bits[i, j] == reply)
                    mass = sum(weights[i] for i in state)
                    for i in state:
                        posterior[a, b, k, i] = weights[i] / mass
    return {
        "pairs": pairs,
        "queries": queries,
        "replies": replies,
        "posterior": posterior,
        "forecast": posterior @ targets,
        "plannedRisk": risks,
        "history": histories,
    }


def report():
    raw = plan_all()
    actual = pred.locked(trial.DEST, SCORE)
    assert (
        tuple(actual["targets"]) == pred.TARGETS and tuple(actual["modes"]) == dev.MODES
    )
    old, cur = raw["pairs"].T
    weights = np.array(
        [np.where(old == cur, float(r), float((1 - r) / 7)) / 8 for r in RATES]
    )
    brier = np.mean((raw["forecast"] - actual["answers"][cur]) ** 2, axis=-1)
    err = raw["posterior"].argmax(axis=-1) != cur
    count = (raw["queries"] >= 0).sum(axis=-1)
    fee = float(dev.FEE)
    per_pair = np.stack([brier + fee * count, err, count, count == 0, brier], axis=-1)
    means = np.einsum("rp,abpc->arbc", weights, per_pair)
    # Reconcile the planned objective with realized results at the assumed prior.
    for i in range(3):
        cost = means[i, i, 0, 1] + fee * means[i, i, 0, 2]
        np.testing.assert_allclose(
            raw["plannedRisk"][i].mean(axis=-1),
            [cost, means[i, i, 1, 0]],
            rtol=0,
            atol=1e-12,
        )
    np.testing.assert_allclose(
        means[1, :, 0, :3], actual["means"][:, 4][:, [4, 0, 1]], rtol=0, atol=1e-12
    )
    gains = means[:, :, 0, 0] - means[:, :, 1, 0]
    return {
        "run": 5771,
        "registration": REG,
        "previous": SCORE,
        "arms": ["cause", "target"],
        "rates": list(map(str, RATES)),
        "columns": COLS,
        "fee": fee,
        "budget": 3,
        "means": means.tolist(),
        "targetGain": gains.tolist(),
        "matchedPrediction": bool(
            gains[1, 1] >= 0.001 and means[1, 1, 1, 2] < means[1, 1, 0, 2]
        ),
        "mismatchPrediction": bool(gains[1, 0] <= 0),
        "axes": "means=assumed,actual,objective,column; actions=assumed,objective,pair,step, -1 padding; plannedRisk=assumed,objective,old",
    }, {**raw, "means": means, "weights": weights, "perPair": per_pair}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
