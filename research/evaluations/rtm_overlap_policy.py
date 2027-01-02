"""Two-probe Bayes planning for exact recovery of a pair of binary labels."""

import numpy as np


def _binary(rows, width):
    values = np.asarray(rows)
    if (
        values.shape != (64, width)
        or values.dtype.kind not in "iu"
        or not np.isin(values, (0, 1)).all()
    ):
        raise ValueError(f"expected 64 binary rows of width {width}")
    return values.astype(np.intp)


def _mass(weights):
    values = np.asarray(weights, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != 64
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not (values > 0).any(axis=1).all()
    ):
        raise ValueError(
            "expected 64 nonnegative finite weights with positive row mass"
        )
    return values


class Plan:
    """Use catalog observations only. Each row is a separate planning problem."""

    def __init__(self, catalog):
        self._hits = _binary([row["hits"] for row in catalog], 14)
        labels = _binary([row["labels"] for row in catalog], 2)
        self._labels = np.eye(4)[2 * labels[:, 0] + labels[:, 1]]

        # Columns indicate world membership in each (reply, joint label) leaf.
        replies = self._hits[:, :, None] == np.arange(2)
        self._single = (replies[..., None] * self._labels[:, None, None, :]).reshape(
            64, -1
        )
        # Enumerate unordered pairs once, in lexicographic tie-breaking order.
        self._left, self._right = np.triu_indices(14, 1)
        both = replies[:, self._left, :, None] & replies[:, self._right, None, :]
        self._pairs = (both[..., None] * self._labels[:, None, None, None, :]).reshape(
            64, -1
        )

    def first(self, mass, fixed=False):
        """Choose one adaptive action, or both actions before seeing any reply."""
        weights = _mass(mass)
        n = len(weights)
        left, right = self._left, self._right
        leaves = (weights @ self._pairs).reshape(n, len(left), 2, 2, 4)
        correct = leaves.max(axis=-1)
        if fixed:
            best = correct.sum(axis=(2, 3)).argmax(axis=1)
            return left[best], right[best]

        # Sum over second replies first. A different second action can win
        # after each possible first reply, including when the pair is reversed.
        scores = np.full((n, 14, 14, 2), -np.inf)
        scores[:, left, right] = correct.sum(axis=3)
        scores[:, right, left] = correct.sum(axis=2)
        return scores.max(axis=2).sum(axis=2).argmax(axis=1)

    def _condition(self, mass, actions, replies, *, one):
        weights = _mass(mass)
        a, r = np.asarray(actions), np.asarray(replies)
        n = len(weights)
        shapes = ((n,),) if one else ((n, 1), (n, 2))
        if (
            a.shape not in shapes
            or a.shape != r.shape
            or a.dtype.kind not in "iu"
            or r.dtype.kind not in "iu"
            or (a < 0).any()
            or (a >= 14).any()
            or not np.isin(r, (0, 1)).all()
        ):
            raise ValueError("invalid action or reply history")
        if one:
            a, r = a[:, None], r[:, None]
        if a.shape[1] == 2 and (a[:, 0] == a[:, 1]).any():
            raise ValueError("a probe cannot be repeated")
        keep = (self._hits.T[a] == r[..., None]).all(axis=1)
        masked = np.where(keep, weights, 0.0)
        if not (masked > 0).any(axis=1).all():
            raise ValueError("no mass compatible with observations")
        return masked, a[:, 0]

    def second(self, mass, actions, replies):
        """Replan the last probe using updated mass and a binding first reply."""
        weights, first = self._condition(mass, actions, replies, one=True)
        n = len(weights)
        leaves = (weights @ self._single).reshape(n, 14, 2, 4)
        scores = leaves.max(axis=-1).sum(axis=-1)
        scores[np.arange(n), first] = -np.inf
        return scores.argmax(axis=1)

    def predict(self, mass, actions, replies):
        """Return the joint MAP code 2 * left + right after one or two probes."""
        weights, _ = self._condition(mass, actions, replies, one=False)
        return (weights @ self._labels).argmax(axis=1)
