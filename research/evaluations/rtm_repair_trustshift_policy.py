"""R6889. Precommit all conditional forecasts for a possible coupling change."""

from itertools import permutations, product

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "e7fb4348db4b236d67b8f27ce89bc84424e63f0b"
READERS = ("local", "frozen", "pooled", "discount", "fresh")
CASES = ("same", "independent", "opposite")
QUALITY = np.asarray([[0.90, 0.75], [0.80, 0.625]])
SIGNS = np.array(list(product((-1, 1), repeat=2)), dtype=np.int8)
RELATIONS = np.array([1, 0, -1])
PAST = 16
WINDOW = 20


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-trustshift-{label}.json"


DEST = file(6889, "policy")


def archive():
    import rtm_repair_dualcheck_data as tools

    prompts, table = tools.library()
    stored = io.load(tools.DEST, PINS[6851])
    np.testing.assert_array_equal(table, stored["table"])
    if (
        table.shape != (6, 2, 4, 2)
        or not np.all(table[..., 0] != table[..., 1])
        or any(len(set(x)) != 4 for x in prompts.reshape(-1, 4))
    ):
        raise ValueError("A feature does not identify its setting")
    pairs = np.array(list(permutations(range(6), 2)))
    ids = np.unique(table, return_inverse=True)[1].reshape(table.shape)
    support = []
    for feature, stage in ((0, 1), (1, 2)):
        response = ids[pairs[:, None, :], feature, stage, ((SIGNS + 1) // 2)[None]]
        decoded = np.where(response == ids[pairs[:, None, :], feature, stage, 1], 1, -1)
        np.testing.assert_array_equal(decoded, np.broadcast_to(SIGNS, (30, 4, 2)))
        support.append(response)
    return {"tools": pairs, "returns": np.stack(support)}


def likelihood(reliability, n, k):
    p = (1 + reliability.prod() * RELATIONS) / 2
    return p ** k[:, None] * (1 - p) ** (n - k)[:, None]


def inference(index, quality):
    a = 2 * quality - 1
    if a.shape != (2,) or not (1 > a[0] > a[1] > 0):
        raise ValueError("Need two informative ordered reliabilities")
    i, n, k = index.T
    if not ((0 <= k) & (k <= n) & (n <= WINDOW) & (0 <= i) & (i <= PAST)).all():
        raise ValueError("Infeasible count")
    h = likelihood(a, np.full(len(i), PAST), i)
    h[:, 1] = 0
    h /= h.sum(-1, keepdims=True)
    current = likelihood(a, n, k)
    discount = h @ np.array([[1 / 2, 1 / 3, 1 / 6], [1 / 3] * 3, [1 / 6, 1 / 3, 1 / 2]])
    fixed = np.broadcast_to([0.0, 1.0, 0.0], h.shape)
    post = np.stack([fixed, h, h * current, discount * current, current], axis=1)
    post = post / post.sum(-1, keepdims=True)
    return post


def probability(coupling, quality):
    if not np.isfinite(coupling).all() or (abs(coupling) > 1 + 1e-14).any():
        raise ValueError("Invalid prior coupling")
    local = SIGNS * (2 * quality - 1)
    c = coupling[..., None, None]
    mean = (local + c * local[:, ::-1]) / (1 + c * local.prod(-1)[:, None])
    return (1 + mean) / 2


def report():
    index = np.array(
        [
            (i, n, k)
            for i in range(PAST + 1)
            for n in range(WINDOW + 1)
            for k in range(n + 1)
        ]
    )
    posterior = np.stack([inference(index, q) for q in QUALITY])
    coupling = posterior @ RELATIONS
    prob = np.stack([probability(c, q) for c, q in zip(coupling, QUALITY, strict=True)])
    oracle = np.stack([probability(RELATIONS, q) for q in QUALITY])
    if prob.shape != (2, 3927, 5, 4, 2) or not ((prob >= 0) & (prob <= 1)).all():
        raise ValueError("Invalid probability table")
    return {
        "run": 6889,
        "registration": REG,
        "sources": [PINS[6851]],
        "methods": READERS,
        "cases": CASES,
        "quality": QUALITY.tolist(),
        "past": PAST,
        "window": WINDOW,
        "layout": "Index rows give old agreements, number of new audit pairs and new agreements. Posterior over +1,0,-1 before live observations. Probabilities by reliability panel, row, method, current response pair and tool. Oracle is separately indexed by actual coupling. The two tool identities only encode response values.",
    }, {
        "index": index,
        "posterior": posterior,
        "coupling": coupling,
        "prob": prob,
        "oracle": oracle,
        **archive(),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
