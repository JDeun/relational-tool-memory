"""R5571. Identify the cause record bound to a relation under both possible orders."""

import numpy as np
import rtm_carry_online_budget_confirmation_alternative_score as s
import torch

from research.runtime.rtm_cause_pair import NAMES, WIDTHS, difference, match

source, m = s.source, s.m
REG = "030f63593cc4aac93e91e262db9c716c0ac9c210"
LOCK = "3bc363d81bca64324ed18c342984997693cd82e790220bef5cf34d8bb60b6985"
DEST = source.ROOT / "rtm-autoresearch-5571-confirmation-record-match.json"
PENALTY = 0.001


def occurrences(idx, steps):
    n = steps.shape[0]
    if idx.shape != (2, 2, n, 9) or (idx < 0).any():
        raise ValueError("Expected two writes, two schedules and nine paths")
    late = steps[:, 6] > steps[:, 5] + 2
    np.testing.assert_array_equal(idx[0, :, ~late], idx[1, :, ~late])
    weights = (
        np.stack([np.ones(n), late])[:, None, :, None]
        / ((1 + late.astype(float)) * 18)[None, None, :, None]
    )
    wt = np.broadcast_to(weights, idx.shape)
    np.testing.assert_allclose(wt.sum((0, 1, 3)), 1, rtol=0, atol=1e-12)
    return wt


def panel(j, locks, ws):
    with m.mix.history(j) as z:
        idx, _, pair, arms = s.panel(j, z, locks, ws)
        weights = occurrences(idx, z[f"steps{j % 4}"])

    def side(pos):
        inputs = pair[pos].tanh().unsqueeze(0).expand(5, -1, -1, -1)
        return (
            inputs,
            *(torch.stack([arm[k][pos] for arm in arms]).tanh() for k in range(4)),
        )

    # Factual-first is a bookkeeping convention. Both input orders are evaluated.
    x, y = side(1), side(0)
    features = difference(x, y)
    for a, b in zip(features, difference(y, x), strict=True):
        assert torch.equal(a, -b)
    return idx, weights, features


def moments(idx, weights, features):
    wt = np.bincount(idx.ravel(), weights=weights.ravel())
    out = []
    for v in features:
        x = v.numpy()
        assert x.shape[:3] == (5, 3, len(wt))
        u = (x * wt[None, None, :, None]).reshape(-1, x.shape[-1]) / 15
        gram = u.T @ x.reshape(u.shape)
        # Reversing both the inputs and centered target preserves both moments.
        out.append(np.column_stack((gram, 0.5 * u.sum(0))))
    return out


def fit(stats, exclude):
    if len(stats) != 4 or exclude not in range(4):
        raise ValueError("Four folds required")
    beta = []
    for k, d in enumerate(WIDTHS):
        a = sum(stats[i][k] for i in range(4) if i != exclude)
        assert a.shape == (d, d + 1) and np.isfinite(a).all()
        scale = np.trace(a[:, :d]) / d
        if scale == 0:
            assert not a.any()
            beta.append(np.zeros(d))
        else:
            gram = a[:, :d] + np.eye(d) * (PENALTY * scale)
            b = np.linalg.solve(gram, a[:, d])
            np.testing.assert_allclose(gram @ b, a[:, d], rtol=1e-9, atol=1e-9)
            beta.append(b)
    return beta


def summarize(panel, beta):
    idx, weights, features = panel
    coeff = tuple(map(torch.from_numpy, beta))
    first = match(features, coeff)
    other = match(tuple(-x for x in features), coeff)
    error = float((first + other - 1).abs().max())
    assert error < 1e-12
    p = torch.stack((first, 1 - other))
    acc = (p > 0.5).double() + 0.5 * (p == 0.5)
    values = torch.stack([(1 - p).square(), acc, (p == 0.5).double()], dim=-1)
    per_record = values.mean((0, 2, 3)).numpy()
    per_history = np.einsum("vathbm,athb->hvm", per_record[:, idx], weights)
    np.testing.assert_allclose(
        per_history[:, -1], [[0.25, 0.5, 1.0]] * len(per_history), rtol=0, atol=1e-12
    )
    return per_history, error


def result(data):
    rows = np.stack([x[0] for x in data])
    summary = rows.mean((0, 1))
    loss, acc, _ = summary.T
    return {
        "means": summary.tolist(),
        "panels": rows.mean(1).tolist(),
        "histories": rows.tolist(),
        "orderError": max(x[1] for x in data),
        "prediction": [
            bool(loss[0] < 0.25 and acc[0] > 0.5),
            bool(loss[0] < loss[5] and acc[0] > acc[5]),
        ],
        "pass": bool(loss[0] < loss[1:].min() and acc[0] > acc[1:].max()),
    }


@torch.no_grad()
def report():
    assert source.sha(s.alt.causes.DEST) == LOCK
    files = s.hashes()
    locks, ws = s.memory.hidden.weights()
    train = []
    for j in range(4):
        train.append(panel(j, locks, ws))
        print("build", j, flush=True)
    stats = [moments(*a) for a in train]
    beta = [fit(stats, i) for i in range(4)]
    transfer = [np.mean(z, axis=0) for z in zip(*beta, strict=True)]
    first = result([summarize(a, b) for a, b in zip(train, beta, strict=True)])
    del train
    rows = []
    for j in range(4, 8):
        rows.append(summarize(panel(j, locks, ws), transfer))
        print("transfer", j, flush=True)
    second = result(rows)
    assert s.hashes() == files
    return {
        "run": 5571,
        "registration": REG,
        "source": LOCK,
        "files": files,
        "names": NAMES,
        "metrics": ["Brier", "accuracy", "ties"],
        "penalty": PENALTY,
        "axes": {
            "histories": "panel history view metric",
            "beta": "excludedPanel view feature",
        },
        "beta": [[w.tolist() for w in row] for row in beta],
        "betaTransfer": [w.tolist() for w in transfer],
        "R5264": first,
        "R5473": second,
        "pass": first["pass"] and second["pass"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    doc = report()
    m.r.pool.prev.cache.write(DEST, doc)
    print(doc["pass"])
