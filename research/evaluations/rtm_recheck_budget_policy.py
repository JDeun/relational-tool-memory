"""R921. One-pass policies trained on the four existing training cohorts."""

import argparse
from pathlib import Path

import numpy as np
import rtm_recheck_budget as budget
import torch

b, trial, ROOT = budget.b, budget.trial, budget.ROOT
PAIRS, NODES = budget.PAIRS, budget.NODES
EMPTY = [NODES.index((-1, j)) for j in range(8)]
METRICS = ("value", "uncertainty", "disagreement", "cause")


def load(path):
    doc = b.fresh.read(path)
    assert doc["run"] == 921 and [r["version"] for r in doc["sets"]] == list(
        budget.VERSIONS
    )
    ref = b.fresh.read(ROOT / "rtm-autoresearch-911-inputs.json.gz")
    assert (
        trial.digest(ref)
        == "5c3954392066b12598d721a091428881d2cf246699789fb3997a285b31c78357"
    )
    assert all(doc[k] == ref[k] for k in ("trainIDs", "heldIDs"))
    labels = np.array([s["y"] for s in ref["sets"][:4]]).reshape(128, 64)
    rows = [r for batch in doc["sets"] for r in batch["cells"]]
    x = np.array([r["x"] for r in rows])
    assert x.shape == (512, 36, 3, 2, 2) and x.min() >= 0
    np.testing.assert_allclose(x.sum((-1, -2, -3)), 1, atol=1e-12, rtol=0)
    return trial.digest(doc), rows, x, labels


def metrics(x):
    # Axes are cause, agreement/disagreement of the next check, binary target.
    reply = x.sum((-1, -3))
    assert reply.min() > 0
    p = x[..., 1].sum(-2)
    total = p.sum(-1)
    reduction = ((p / reply - total[..., None]) ** 2 * reply).sum(-1)
    cause = x.sum(-1)
    between = cause / reply[..., None, :] - cause.sum(-1, keepdims=True)
    spread = (between**2 * reply[..., None, :]).sum((-2, -1))
    assert np.all(reduction <= total * (1 - total) + 1e-12)
    return {
        "value": reduction,
        "uncertainty": total * (1 - total),
        "disagreement": reply[..., 1],
        "cause": spread,
    }


def opportunity(values):
    # Remaining values are averaged over training rows at the same ordinal position.
    assert values.shape == (128, 8)
    future = np.full((9, 3), -np.inf)
    future[:, 0] = 0.0
    price = np.zeros((8, 3))
    for j in reversed(range(8)):
        for k in range(1, min(8 - j, 2) + 1):
            take = values[:, j] + future[j + 1, k - 1]
            wait = future[j + 1, k]
            future[j, k] = np.maximum(take, wait).mean()
            if k < 8 - j:
                price[j, k] = wait - future[j + 1, k - 1]
    assert np.isfinite(price).all()
    return price


def choose(at):
    selected = []
    for j in range(8):
        left = 2 - len(selected)
        if not left:
            break
        if left == 8 - j or at(selected[0] if selected else -1, j) >= 0:
            selected.append(j)
    assert len(selected) == 2
    return PAIRS.index(tuple(selected))


def active(first, j):
    return 8 - j > (2 if first == -1 else 1)


def rank(margin):
    assert margin.shape[-1] == len(NODES)
    return np.array(
        [
            choose(lambda first, j, row=row: row[NODES.index((first, j))])
            for row in margin
        ]
    )


def expected(x):
    values = metrics(x)
    return {k: opportunity(v[:128, EMPTY]) for k, v in values.items()}


def margins(x, prices):
    vals = metrics(x)
    return {
        name: v - np.array([prices[name][j, 2 if i == -1 else 1] for i, j in NODES])
        for name, v in vals.items()
    }


def controls(rows, x, y):
    prices = expected(x[:128])
    trained = np.array([r["p"] for r in rows[:128]])
    losses = ((trained - y[:, None, :]) ** 2).mean((0, 2))
    policy = {
        "first": np.zeros(384, dtype=int),
        "last": np.full(384, 27, dtype=int),
        "trainingPair": np.full(384, losses.argmin(), dtype=int),
    }
    # Only the selected prefix's margin is inspected. The policy never sees the outcome table.
    margin = margins(x[128:], prices)
    for name, values in margin.items():
        policy[name] = rank(values)
    return policy, {
        "prices": {k: v.tolist() for k, v in prices.items()},
        "pairLoss": losses.tolist(),
    }


def freeze(path, target):
    key, rows, x, y = load(path)
    choice, meta = controls(rows, x, y)
    data = {
        "run": 921,
        "inputs": key,
        "choice": {k: v.tolist() for k, v in choice.items()},
        "training": meta,
        "pairs": list(PAIRS),
        "nodes": list(NODES),
    }
    b.fresh.write(target, data)
    print(trial.digest(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(1)
    args = parser.parse_args()
    freeze(args.input, args.output)
