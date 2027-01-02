"""R7938. Bound worst regret from below with exact endpoint audit counts."""

from itertools import product

import numpy as np
import rtm_repair_memoparalleldecay_verify as decay
import rtm_repair_memoparallelvalue_verify as value
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoreviseorder_verify import _RATES


def _regrets(before, after, pairs):
    # Integer costs conditional on each latent pair and recheck rate.
    a, b = np.array(_RATES).T[:, :, None]
    old, current = np.array(pairs).T
    keep = np.broadcast_to(17 * a + 70 * b, (5, 25))
    costs = (keep, 17 * b + 70 * current, 17 * a + 70 * current)
    endpoints = []
    for prior in (np.ones(25, dtype=int), 5 * (old == current)):
        # Each cell is a joint loss, including the probability of the
        # particular audit history. Subtract its optimum before mixing.
        losses = np.stack([before.T @ (c * prior) @ after for c in costs], -1)
        endpoints.append(losses - losses.min(-1, keepdims=True))
    # Five equally likely original pairs, 25 recheck prior units, 36
    # independent audits in twentieths and one cost in units of 1/(20*256).
    return np.stack(endpoints), 5 * 25 * 20**36 * 20 * 256


def _certificate(x):
    weights = np.asarray(x["weights"])
    rho = np.asarray(x["rho"])
    if (
        weights.shape != (169, 45, 3)
        or weights.dtype.kind != "f"
        or not ((weights >= 0) & (weights <= 1)).all()
        or not np.allclose(weights.sum(-1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Invalid per-history action weights")
    if rho.shape != () or rho.dtype.kind != "f" or not 0 <= rho.item() <= 1:
        raise ValueError("Invalid endpoint mixture rho")

    pairs = list(product(decay._GRID, repeat=2))
    before = decay._histories(_RATES, 12, 12)
    after = decay._histories(pairs, 8, 4)
    regrets, denom = _regrets(before, after, pairs)
    # Every randomized rule has worst regret at least its weighted mean.
    # The best such mean minimizes independently at each observed history.
    num, scale = float(rho).as_integer_ratio()
    mixed = (scale - num) * regrets[0] + num * regrets[1]
    lower = mixed.min(-1).sum() / (scale * denom)
    # All binary floating point weights share a power-of-two denominator.
    # Recount action mass and endpoint regret exactly before the final division.
    ratios = [float(p).as_integer_ratio() for p in weights.flat]
    unit = max(d for _, d in ratios)
    tickets = np.array([n * (unit // d) for n, d in ratios], dtype=object).reshape(
        weights.shape
    )
    total = (regrets * tickets).sum((1, 2, 3))
    realized = np.asarray(total / (denom * unit), dtype=float)
    selected = (before @ tickets.reshape(169, -1)).reshape(5, 45, 3)
    action = np.asarray((after @ selected) / (20**36 * unit), dtype=float)
    return action, lower, realized


def verify(z, x, y):
    action, lower, realized = _certificate(x)
    base, optimum, _ = value._policy()
    policy = {k: base[k] for k in ("rates", "old", "current", "cost", "prior")}
    schedule = np.zeros((5, 25, 4, 3, 2))
    schedule[:, :, :3] = base["action"][:, :, :3]
    schedule[:, :, 3, 0, 0] = action[..., 0]
    schedule[:, :, 3, 1, 1] = action[..., 1]
    schedule[:, :, 3, 2, 0] = action[..., 2]
    policy["action"] = schedule
    _check({k: x[k] for k in policy}, policy)
    result = value._scores(z, policy, optimum)
    del result["value"]
    excess = result["excess"][[0, 2]]
    result["worst"] = excess.max(0)
    np.testing.assert_allclose(realized, excess[:, 3], rtol=0, atol=1e-12)
    upper = result["worst"][3]
    np.testing.assert_allclose(lower, upper, rtol=0, atol=1e-12, err_msg="Minimax gap")
    _check({k: y[k] for k in result}, result)
    return {**result, "lower": np.asarray(lower), "upper": np.asarray(upper)}


def report(*, save=False):
    import rtm_repair_memopersistregret_policy as p

    io, PINS, src = p.io, p.PINS, p.src
    sources = (7903, 7936, 7937)
    paths = (src.file(7903, "policy"), p.DEST, p.file(7937, "score"))
    result = verify(
        *(io.load(path, PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7938,
        "registration": p.REG,
        "sources": [PINS[n] for n in sources],
        "layout": "Use integer audit counts to minimize a mixture of endpoint regrets. Compare this lower bound with the supplied rule's worst excess loss. Recompute all action probabilities, losses, calls and reader 3 scores.",
    }
    if save:
        io.save(p.file(7938, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
