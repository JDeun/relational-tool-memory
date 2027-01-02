"""R8750–8752. Paired effects of contrasting the two source continuations."""

from fractions import Fraction

import numpy as np

SEED = 875001


def _inputs(pred, future, choice, target):
    arrays = tuple(map(np.asarray, (pred, future, choice, target)))
    shapes = ((2, 5, 64, 4, 2), (64, 4, 2), (64,), (64, 4))
    for x, shape, limit in zip(arrays, shapes, (8, 8, 2, 8), strict=True):
        if x.dtype != np.int64 or x.shape != shape or ((x < 0) | (x >= limit)).any():
            raise ValueError("Expected complete int64 date and source panels")
    return arrays


def effects(pred, future, choice, target):
    """Score adherence and true dates separately under each candidate set.

    Delta and interval columns compare symmetric copy to ordinary copy on
    pooled source adherence, both instructions jointly, and truth after choice.
    """
    pred, future, choice, target = _inputs(pred, future, choice, target)
    follows = pred == future
    both = follows.all(axis=-1)
    chosen = np.take_along_axis(pred, choice[None, None, :, None, None], axis=-1)
    right = chosen[..., 0] == target
    instructed = follows.sum(axis=(2, 3))
    joint = both.sum(axis=(2, 3))
    complete = both.all(axis=-1).sum(axis=-1)
    truth = right.sum(axis=(2, 3))

    scores = np.stack((follows.sum(axis=-1), both, right), axis=2)
    # Each block of eight policies stays together for both views and all metrics.
    blocks = (scores[:, 1] - scores[:, 0]).reshape(2, 3, 8, 8, 4).sum(axis=(3, 4))
    counts = blocks.sum(axis=-1)
    sizes = np.array([512, 256, 256])
    draws = np.random.default_rng(SEED).integers(8, size=(4096, 8))
    freq = np.zeros((4096, 8), dtype=np.int64)
    np.add.at(freq, (np.arange(4096)[:, None], draws), 1)
    samples = (freq @ blocks.reshape(6, 8).T).reshape(4096, 2, 3) / sizes
    pooled = instructed.sum(axis=-1)
    return {
        "instructed": instructed,
        "joint": joint,
        "complete": complete,
        "truth": truth,
        "delta": counts / sizes,
        "interval": np.moveaxis(np.quantile(samples, [0.025, 0.975], axis=0), 0, -1),
        "improved": (
            (100 * counts[:, 0] >= 5 * 512)
            & (100 * counts[:, 1] >= 5 * 256)
            & (counts[:, 2] >= 0)
        ),
        "criteria": (
            (10 * instructed[:, 1] >= 9 * 256).all(axis=1)
            & (5 * joint[:, 1] >= 4 * 256)
            & (5 * complete[:, 1] >= 3 * 64)
            & (100 * (pooled[:, 3] - pooled[:, 1]) <= 2 * 512)
        ),
    }


def recount(pred, future, choice, target):
    """Walk individual orders and replay the same template draws by direct gathers."""
    pred, future, choice, target = _inputs(pred, future, choice, target)
    instructed = np.zeros((2, 5, 2), dtype=np.int64)
    joint = np.zeros((2, 5), dtype=np.int64)
    complete = np.zeros_like(joint)
    truth = np.zeros_like(joint)
    totals = np.zeros((8, 2, 2, 3), dtype=np.int64)
    for condition, arm in np.ndindex(2, 5):
        for policy, rows in enumerate(pred[condition, arm]):
            successes = 0
            for order, row in enumerate(rows):
                ok = row == future[policy, order]
                pair = bool(ok[0] and ok[1])
                delivered = row[choice[policy]] == target[policy, order]
                instructed[condition, arm] += ok
                successes += pair
                truth[condition, arm] += delivered
                if arm <= 1:
                    totals[policy // 8, condition, arm] += [
                        int(ok[0]) + int(ok[1]),
                        pair,
                        delivered,
                    ]
            joint[condition, arm] += successes
            complete[condition, arm] += successes == 4

    draws = np.random.default_rng(SEED).integers(8, size=(4096, 8))
    sampled = totals[draws].sum(axis=1)
    denominators = [512, 256, 256]
    changes = (sampled[:, :, 1] - sampled[:, :, 0]) / denominators
    delta = np.empty((2, 3))
    improved = np.empty(2, dtype=bool)
    criteria = np.empty(2, dtype=bool)
    for i in range(2):
        copy, symmetric, _, explicit, _ = instructed[i].sum(axis=1).tolist()
        gains = (
            Fraction(symmetric - copy, 512),
            Fraction(int(joint[i, 1] - joint[i, 0]), 256),
            Fraction(int(truth[i, 1] - truth[i, 0]), 256),
        )
        delta[i] = gains
        improved[i] = min(gains[:2]) >= Fraction(1, 20) and gains[2] >= 0
        criteria[i] = (
            Fraction(int(min(instructed[i, 1])), 256) >= Fraction(9, 10)
            and Fraction(int(joint[i, 1]), 256) >= Fraction(4, 5)
            and Fraction(int(complete[i, 1]), 64) >= Fraction(3, 5)
            and Fraction(explicit - symmetric, 512) <= Fraction(1, 50)
        )
    return {
        "instructed": instructed,
        "joint": joint,
        "complete": complete,
        "truth": truth,
        "delta": delta,
        "interval": np.percentile(changes, [2.5, 97.5], axis=0).transpose(1, 2, 0),
        "improved": improved,
        "criteria": criteria,
    }
