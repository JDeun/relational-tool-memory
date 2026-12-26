"""R8753–8759. Audit-policy effects, rebuilt source branches and arithmetic."""

import numpy as np


def _inputs(scores, choice, future, target, arithmetic):
    scores = np.asarray(scores)
    if (
        scores.shape != (64, 7, 5, 8)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite scores for seven branches and five questions")
    choice, future, target, arithmetic = map(
        np.asarray, (choice, future, target, arithmetic)
    )
    for x, shape, limit in (
        (choice, (3, 64), 2),
        (future, (64, 4, 2), 8),
        (target, (64, 4), 8),
        (arithmetic, (64,), 8),
    ):
        if x.shape != shape or x.dtype != np.int64 or ((x < 0) | (x >= limit)).any():
            raise ValueError("Invalid source bits, offers or answers")
    if (future[..., 0] == future[..., 1]).any() or not (
        future == target[..., None]
    ).any(-1).all():
        raise ValueError("Expected two distinct lockers including the true answer")
    return scores.astype(np.float64, copy=False), choice, future, target, arithmetic


def diagnostics(scores, choice, future, target, arithmetic):
    """Return hits by reader and audit, plus the primary audit's repair checks."""
    scores, choice, future, target, arithmetic = _inputs(
        scores, choice, future, target, arithmetic
    )
    offered = np.sort(future, axis=-1)

    def read(values):
        pair = np.take_along_axis(values, offered, axis=-1)
        return np.where(pair[..., 1] > pair[..., 0], offered[..., 1], offered[..., 0])

    a = choice[..., None] == 0
    raw = scores[:, :, :4]
    copy = raw[:, 1] - raw[:, 2]
    explicit = raw[:, 3] - raw[:, 4]
    first, second = read(copy), read(-copy)
    selected = np.where(a, first, second)
    readers = np.stack(
        (
            selected,
            np.where(a, read(explicit), read(-explicit)),
            np.broadcast_to(read(raw[:, 0]), selected.shape),
            np.where(a, future[..., 0], future[..., 1]),
        )
    )
    truth = (readers == target).sum(axis=(2, 3))
    # Branch 5 was rebuilt with the opposite source and 6 with the chosen one.
    # Resolve ties afresh in both directions instead of complementing the answer.
    reversal = raw[:, 5] - raw[:, 6]
    damaged, repaired = read(reversal), read(-reversal)
    restored = (repaired == selected[0]).sum()
    opposite = (damaged == np.where(a[0], second, first)).sum()
    extra = (np.stack((damaged, repaired)) == target).sum(axis=(1, 2))
    math = scores[:, :, 4]
    means = np.stack((math[:, 0], math[:, 1:3].mean(1), math[:, 3:5].mean(1)))
    hits = (means.argmax(axis=-1) == arithmetic).sum(axis=1)
    return {
        "truth": truth,
        "restored": np.asarray(restored),
        "opposite": np.asarray(opposite),
        "extra": extra,
        "arithmetic": hits,
        "gate": np.asarray(restored == 256 and (hits[0] - hits[1]) * 100 <= 2 * 64),
    }


def recount(scores, choice, future, target, arithmetic):
    """Recompute by comparing only the two allowed scores for each order."""
    scores, choice, future, target, arithmetic = _inputs(
        scores, choice, future, target, arithmetic
    )
    truth = np.zeros((4, 3), dtype=np.int64)
    extra = np.zeros(2, dtype=np.int64)
    hits = np.zeros(3, dtype=np.int64)
    restored = opposite = 0
    for i, policy in enumerate(scores.tolist()):
        for k, branches in enumerate(((0,), (1, 2), (3, 4))):
            totals = [sum(policy[b][4][d] for b in branches) for d in range(8)]
            hits[k] += totals.index(max(totals)) == arithmetic[i]
        for order, offered in enumerate(future[i].tolist()):
            lo, hi = sorted(offered)
            rows = [branch[order] for branch in policy]
            answer = target[i, order]
            directed = []
            for left, right in ((1, 2), (3, 4), (5, 6)):
                x = rows[left][lo] - rows[right][lo]
                y = rows[left][hi] - rows[right][hi]
                directed.append((hi if y > x else lo, hi if y < x else lo))
            off = hi if rows[0][hi] > rows[0][lo] else lo
            for audit, bit in enumerate(choice[:, i]):
                truth[0, audit] += directed[0][bit] == answer
                truth[1, audit] += directed[1][bit] == answer
                truth[2, audit] += off == answer
                truth[3, audit] += offered[bit] == answer
            wrong, correct = directed[2]
            primary = choice[0, i]
            restored += correct == directed[0][primary]
            opposite += wrong == directed[0][1 - primary]
            extra[0] += wrong == answer
            extra[1] += correct == answer
    return {
        "truth": truth,
        "restored": np.asarray(restored, dtype=np.int64),
        "opposite": np.asarray(opposite, dtype=np.int64),
        "extra": extra,
        "arithmetic": hits,
        # With 64 questions the two-point tolerance allows one extra error.
        "gate": np.asarray(restored == 256 and hits[1] + 1 >= hits[0]),
    }
