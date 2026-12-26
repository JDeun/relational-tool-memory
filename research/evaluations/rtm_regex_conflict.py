"""R5784. Model-dependent value of fully resolving one ambiguous history bit."""

from itertools import combinations

import numpy as np
import rtm_regex_reliability_score as score
from rtm_carry_online_budget_confirmation_source_frontier import store_results

REG = "4bc07fba6af71ee333f66fbdb30834681a965705"
SHA = "6c67cea874cad07ce0deb6786c325ed83d4b61236d40f082621dccb90140f93a"
DEST = score.DEST.with_name("rtm-autoresearch-5784-regex-conflict.json")
HORIZONS = (1, 4, 16)
FEE = 0.02
KEYS = ("run", "registration", "source", "seeds", "horizons", "price")


def risk(p, cost):
    return (p[..., None] * cost[0] + (1 - p[..., None]) * cost[1]).min(-1)


def resolve(p, q, cost):
    if not (
        p.shape == q.shape
        and np.isfinite(cost).all()
        and all(((x >= 0) & (x <= 1)).all() for x in (p, q))
    ):
        raise ValueError("Invalid pair of probabilities")
    a = risk(p, cost)
    b = risk(q, cost)

    def value(w):
        return risk(q + w * (p - q), cost) - (b + w * (a - b))

    candidates = [np.zeros_like(p), np.ones_like(p)]
    slope = cost[0] - cost[1]
    for i, j in combinations(range(cost.shape[1]), 2):
        diff = slope[i] - slope[j]
        if diff == 0:
            continue
        crossing = (cost[1, j] - cost[1, i]) / diff
        if 0 < crossing < 1:
            root = np.divide(crossing - q, p - q, out=np.zeros_like(p), where=(p != q))
            candidates.append(root.clip(0.0, 1.0))
    candidates = np.stack(candidates)
    values = value(candidates)
    optimum = np.take_along_axis(candidates, values.argmax(0)[None], axis=0)[0]
    exact = np.maximum(values.max(0), 0)
    half = np.maximum(value(0.5), 0)
    if np.any(values < -1e-12) or np.any(exact < half - 1e-12):
        raise ArithmeticError("Invalid envelope")
    return half, exact, optimum


def check_grid(p, q, cost, exact, n=1024):
    # Evaluate independent one-step regrets of each fixed policy on a uniform grid.
    x = p[..., None] * cost[0] + (1 - p[..., None]) * cost[1]
    y = q[..., None] * cost[0] + (1 - q[..., None]) * cost[1]
    x -= x.min(axis=-1, keepdims=True)
    y -= y.min(axis=-1, keepdims=True)
    best = np.zeros_like(p)
    for i in range(n + 1):
        best = np.maximum(best, ((i * x + (n - i) * y) / n).min(-1))
    bound = np.abs(x - y).max(axis=-1) / (2 * n)
    if ((best > exact + 1e-12) | (exact > best + bound + 1e-12)).any():
        raise ArithmeticError("Weight grid disagrees with envelope")
    return float((exact - best).max())


def report():
    v = score.pred.data.base.pred.locked(score.pred.DEST, score.SHA)
    truth = score.pred.data.base.pred.locked(score.DEST, SHA)
    costs = truth["costs"][..., 0]
    np.testing.assert_allclose(costs, v["costs"], atol=1e-12, rtol=0)
    p, q = v["probabilities"][:, :2, score.K].transpose(1, 0, 2)
    # Canonicalize by match status. No privileged orientation for either version.
    same = v["x"][:, -1, -1].astype(bool)
    assert np.array_equal(v["badX"][:, -1, -1], ~same)
    yes, no = np.where(same, p, q), np.where(same, q, p)
    half, exact, w = resolve(yes, no, costs)
    error = check_grid(yes, no, costs, exact)
    value = np.stack([half, exact])
    net = value[:, :, None, :] * np.array(HORIZONS)[None, None, :, None] - FEE
    counts = (net > 1e-12).sum(-1)
    rates = counts / len(same)
    return (
        {
            "run": 5784,
            "registration": REG,
            "source": SHA,
            "seeds": score.m.SEEDS,
            "horizons": HORIZONS,
            "price": FEE,
            "gridMax": error,
            "mean": value.mean(-1).tolist(),
            "max": value.max(-1).tolist(),
            "counts": counts.tolist(),
            "singlePrediction": (rates[:, :, 0] < 0.10).tolist(),
            "reusePrediction": (rates[:, :, 2] - rates[:, :, 0] >= 0.10).tolist(),
            "axes": "counts=prior [equal,most favorable],seed,horizon; values=prior,seed,history; w=seed,history; no labels used to select a prior",
        },
        {
            "costs": costs,
            "yes": yes,
            "no": no,
            "values": value,
            "w": w,
            "net": net,
            "counts": counts,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
