"""Two-question delivery plans under uncertainty about exception retention."""

from itertools import permutations, product

import numpy as np
from rtm_repair_memodaytree_plan import solve

# Each row indexes the four (i, r, j) cells used by a tree. Enumerating
# continuations in increasing receipt order makes r=3 the fastest dial.
_CELLS = np.array(
    [
        [16 * i + 4 * r + j for r, j in enumerate(follow)]
        for i in range(4)
        for follow in product([k for k in range(4) if k != i], repeat=4)
    ],
    dtype=np.int64,
)


def _pick(hits):
    """Compare integer counts for each fixed reader, before normalization."""
    oracle = hits.max(axis=1)
    worst = (oracle[:, None] - hits).max(axis=-1)
    average = hits.sum(axis=-1)
    eligible = worst == worst.min(axis=1, keepdims=True)
    # All four environments have equal total weight. First argmax on the
    # original tree axis implements the final tie break for both policies.
    uniform = average.argmax(axis=1)
    minimax = np.where(eligible, average, -1).argmax(axis=1)
    tree = np.stack((uniform, minimax), axis=-1)
    selected = hits[
        np.arange(len(hits))[:, None, None], tree, np.arange(4)[None, :, None]
    ]
    return tree, selected, oracle


def _batch(a, h, item, predictions, best):
    n = len(a)
    old, now, keep = np.indices((4, 4, 2)).reshape(3, 32)
    match = a == h[:, None]
    likelihood = np.where(match, 9, 1).prod(axis=-1, dtype=np.int64)
    base = likelihood[:, old] * np.where(old == now, 3, 1)
    # LL, LH, HL, HH. The first letter applies to a stable supplier.
    stable, changed = np.array(list(product((1, 9), repeat=2)), dtype=np.int64).T
    retained = np.where((old == now)[:, None], stable, changed)
    weight = base[..., None] * np.where(keep[:, None], retained, 10 - retained)
    days = np.where(
        (~match[:, old]) & (keep[None, :, None] == 1), h[:, None], a[:, now]
    )
    rows = np.arange(n)[:, None]
    target = days[rows, np.arange(32), item[:, None]]
    # The fourth reader is fixed at its uniform-posterior decision even
    # when a different environment is used to weight the observed worlds.
    readers = np.concatenate(
        (predictions.astype(np.int64, copy=False), best[..., None]), axis=-1
    )
    branch = np.zeros((n, 4, 4, 4, 4, 4), dtype=np.int64)
    for i, j in permutations(range(4), 2):
        r, s = days[:, :, i], days[:, :, j]
        hit = readers[rows, i, r, j, s] == target[..., None]
        np.add.at(branch[:, i, :, j], (rows, r), hit[..., None] * weight[:, :, None, :])
    table = branch.reshape(n, 64, 4, 4)
    hits = table[:, _CELLS[:, 0]]
    for r in range(1, 4):
        hits += table[:, _CELLS[:, r]]
    tree, selected, oracle = _pick(hits)
    total = weight.sum(axis=1)
    return tree, selected / total[:, None, None], oracle / total[:, None]


def robust(a, h, item, predictions):
    """Return uniform and minimax-regret tree IDs and their expected accuracy.

    Readers are internal, external, learned direct, and fixed uniform Bayes.
    The final accuracy axis orders retention environments LL, LH, HL, HH.
    Oracle varies the tree for each environment but keeps its reader fixed.
    """
    a, h, item, predictions = map(np.asarray, (a, h, item, predictions))
    best = solve(a, h, item, predictions)["best"]
    n = len(a)
    tree = np.empty((n, 4, 2), dtype=np.int64)
    value = np.empty((n, 4, 2, 4), dtype=np.float64)
    oracle = np.empty((n, 4, 4), dtype=np.float64)
    for start in range(0, n, 128):
        b = slice(start, start + 128)
        tree[b], value[b], oracle[b] = _batch(
            a[b], h[b], item[b], predictions[b], best[b]
        )
    return {"tree": tree, "value": value, "oracle": oracle, "best": best}
