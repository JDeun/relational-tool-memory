"""Unit ridge edits restricted to one complete, predeclared group."""

import numpy as np


def _array(a, dtype, ndim):
    return (
        isinstance(a, np.ndarray)
        and not np.ma.isMaskedArray(a)
        and a.dtype == dtype
        and a.ndim == ndim
    )


def _labels(y, size):
    if (
        not _array(y, np.float64, 1)
        or len(y) != size
        or not ((y == -1.0) | (y == 1.0)).all()
    ):
        raise ValueError("Expected matching float64 labels in {-1, +1}")


def _round(weight):
    with np.errstate(over="raise", invalid="raise"):
        result = weight.astype(np.float32)
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite ridge coefficients")
    return result


class BlockBank:
    """Cache grouped inverse blocks and projected responses, without the design.

    For K = I + X X.T and A = inv(K), the rows of A.T @ X give the effect
    of each label on the coefficients. A deletion also needs A[J,J] for the
    deleted group J. Cross-group inverse blocks are never retained.
    """

    __slots__ = ("_a0", "_blocks", "_w", "_y")

    def __init__(self, x, y, groups):
        if (
            not _array(x, np.float64, 2)
            or not x.size
            or not x.flags.c_contiguous
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected a finite nonempty C-order float64 design matrix")
        x = np.asarray(x)
        n = len(x)
        _labels(y, n)
        if not _array(groups, np.int64, 1) or len(groups) != n:
            raise ValueError("Expected one int64 group ID per observation")
        groups = np.asarray(groups)
        ids = np.unique(groups)
        if not np.array_equal(ids, np.arange(len(ids))):
            raise ValueError("Group IDs must be contiguous starting at zero")

        self._y = np.array(y, copy=True, order="C")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            gram = x @ x.T
            gram.flat[:: n + 1] += 1.0
            self._a0 = np.linalg.solve(gram, self._y).copy()
            self._w = x.T @ self._a0
            inverse = np.linalg.solve(gram, np.eye(n))
            del gram
            projected = inverse.T @ x
        blocks = []
        for group in ids:
            rows = np.flatnonzero(groups == group).copy()
            principal = inverse[np.ix_(rows, rows)].copy(order="C")
            response = np.take(projected, rows, axis=0)
            blocks.append((rows, principal, response))
        self._blocks = tuple(blocks)
        for a in self._arrays():
            if not np.isfinite(a).all():
                raise ArithmeticError("Nonfinite group cache")
            a.flags.writeable = False

    def _arrays(self):
        yield self._y
        yield self._a0
        yield self._w
        for block in self._blocks:
            yield from block

    @property
    def bytes(self):
        """Retained array payload, including the row IDs of every group."""
        return sum(a.nbytes for a in self._arrays())

    @property
    def weight(self):
        """A fresh FP32 copy of the original coefficients."""
        return _round(self._w)

    def edit(self, rows, values):
        """Replace signed labels, or delete with None, for exactly one group.

        Edits are independent. The original FP64 weights are rounded only
        after the group's entire contribution has been applied.
        """
        if (
            not _array(rows, np.int64, 1)
            or not len(rows)
            or rows[0] < 0
            or rows[-1] >= len(self._y)
            or (rows[1:] <= rows[:-1]).any()
        ):
            raise ValueError("Expected nonempty strictly increasing int64 row indices")
        for indices, principal, response in self._blocks:
            if indices[0] == rows[0] and np.array_equal(rows, indices):
                break
        else:
            raise ValueError("An edit must cover exactly one complete group")

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if values is None:
                if len(rows) == len(self._y):
                    return np.zeros(self._w.shape, dtype=np.float32)
                correction = np.linalg.solve(principal, self._a0[indices])
                return _round(self._w - correction @ response)
            _labels(values, len(indices))
            difference = np.asarray(values) - self._y[indices]
            if not difference.any():
                return self.weight
            return _round(self._w + difference @ response)
