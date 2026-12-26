"""R8440–45. Integer replay of four retention laws and all 324 probe trees."""

from itertools import product

import numpy as np
from rtm_repair_memodaytree_check import _codes, _hypotheses


def _laws(weights):
    """Scale each old/current/keep hypothesis in LL, LH, HL, HH order."""
    factors = []
    for old, now, keep in product(range(4), range(4), (False, True)):
        retention = (1, 1, 9, 9) if old == now else (1, 9, 1, 9)
        factors.append([p if keep else 10 - p for p in retention])
    law = weights[..., None] * np.array(factors, dtype=np.int64)
    # Every supplier pair has the same total factor of ten in every law.
    total = law.sum(1)
    np.testing.assert_array_equal(total, np.repeat(total[:, :1], 4, axis=1))
    return law, total


def _branches(a, h, item, predictions):
    n = len(h)
    days, weights = _hypotheses(a, h)
    law, total = _laws(weights)
    rows = np.arange(n)[:, None]
    world = np.arange(32)
    target = days[rows, world, item[:, None]]
    best = np.empty((n, 4, 4, 4, 4), dtype=np.int64)
    # One contribution per first SKU, its receipt and the next SKU.
    gains = np.zeros((n, 4, 4, 4, 4, 4), dtype=np.int64)
    for i, j in product(range(4), repeat=2):
        r, s = days[:, :, i], days[:, :, j]
        votes = np.zeros((n, 4, 4, 4), dtype=np.int64)
        np.add.at(votes, (rows, r, s, target), weights)
        # Uniform Bayes remains fixed under all four laws. Unreachable
        # branches have four zero votes, so the first day code wins.
        day = votes.argmax(-1)
        best[:, i, :, j] = day
        if i == j:
            continue
        hit = np.empty((n, 32, 4), dtype=bool)
        hit[:, :, :3] = predictions[rows, i, r, j, s] == target[..., None]
        hit[:, :, 3] = day[rows, r, s] == target
        np.add.at(gains[:, i, :, j], (rows, r), hit[..., None] * law[:, :, None, :])
    return best, gains, total


def _batch(a, h, item, predictions):
    best, gains, total = _branches(a, h, item, predictions)
    n = len(h)
    # The last response's question varies fastest within each root.
    trees = np.empty((n, 324, 4, 4), dtype=np.int64)
    for i in range(4):
        options = [j for j in range(4) if j != i]
        children = np.array(list(product(options, repeat=4)))
        block = trees[:, 81 * i : 81 * (i + 1)]
        block.fill(0)
        for r in range(4):
            block += gains[:, i, r][:, children[:, r]]

    oracle = trees.max(axis=1)
    pooled = trees.sum(axis=-1)
    regret = (oracle[:, None] - trees).max(axis=-1)
    eligible = regret == regret.min(axis=1, keepdims=True)
    uniform = pooled.argmax(axis=1)
    robust = np.where(eligible, pooled, -1).argmax(axis=1)
    tree = np.stack((uniform, robust), axis=2)
    hits = trees[np.arange(n)[:, None, None], tree, np.arange(4)[None, :, None]]
    return {
        "tree": tree,
        "value": hits / total[:, None, None, :],
        "oracle": oracle / total[:, None, :],
        "best": best,
    }


def verify(a, h, item, predictions, plan):
    """Check tree IDs, conditional values, reader optima and every Bayes leaf."""
    n = len(h)
    if not n:
        raise ValueError("Empty panel")
    a = _codes(a, (n, 4, 8), 0, 3)
    h = _codes(h, (n, 8), 0, 3)
    item = _codes(item, (n,), 4, 7)
    predictions = _codes(predictions, (n, 4, 4, 4, 4, 3), 0, 3)
    for key, shape, dtype in (
        ("tree", (n, 4, 2), np.int64),
        ("value", (n, 4, 2, 4), np.float64),
        ("oracle", (n, 4, 4), np.float64),
        ("best", (n, 4, 4, 4, 4), np.int64),
    ):
        if plan[key].shape != shape or plan[key].dtype != dtype:
            raise ValueError(f"Unexpected {key} shape or dtype")
    for start in range(0, n, 128):
        block = slice(start, start + 128)
        expected = _batch(a[block], h[block], item[block], predictions[block])
        for key, result in expected.items():
            actual = plan[key][block]
            if result.dtype.kind == "f":
                np.testing.assert_allclose(
                    actual, result, rtol=0, atol=1e-12, equal_nan=False, err_msg=key
                )
            else:
                np.testing.assert_array_equal(actual, result, err_msg=key)
    return True
