"""Unit-ridge edits for one complete observation group without cached duals."""

import numpy as np


def _vector(a, dtype):
    return (
        isinstance(a, np.ndarray)
        and not np.ma.isMaskedArray(a)
        and a.ndim == 1
        and a.dtype == dtype
    )


def _labels(a, size):
    if not _vector(a, np.float64) or len(a) != size or not ((a == 1) | (a == -1)).all():
        raise ValueError("Expected one signed FP64 label per selected row")


def _project(x, dual):
    weight = (x.T @ dual).astype(np.float32)
    if not np.isfinite(weight).all():
        raise ArithmeticError("Nonfinite ridge coefficients")
    return weight


class ReducedBank:
    """Retain the design, labels, group IDs, original FP32 fit and inverse."""

    __slots__ = ("_groups", "_inverse", "_weight", "_x", "_y")

    def __init__(self, x, y, groups):
        if (
            not isinstance(x, np.ndarray)
            or np.ma.isMaskedArray(x)
            or x.ndim != 2
            or not x.size
            or x.dtype != np.float64
            or not x.flags.c_contiguous
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected a finite nonempty C-order FP64 design")
        n = len(x)
        _labels(y, n)
        if not _vector(groups, np.int64) or len(groups) != n:
            raise ValueError("Expected one int64 group ID per row")
        ids = np.unique(groups)
        if not np.array_equal(ids, np.arange(len(ids), dtype=np.int64)):
            raise ValueError("Group IDs must start at zero and have no gaps")
        self._x = np.array(x, order="C", copy=True)
        self._y = np.array(y, order="C", copy=True)
        self._groups = np.array(groups, order="C", copy=True)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            gram = self._x @ self._x.T
            gram.flat[:: n + 1] += 1
            if not np.isfinite(gram).all():
                raise ArithmeticError("Nonfinite observation Gram matrix")
            self._weight = _project(self._x, np.linalg.solve(gram, self._y))
            self._inverse = np.linalg.solve(gram, np.eye(n)).copy()
        if not np.isfinite(self._inverse).all():
            raise ArithmeticError("Nonfinite inverse")
        for array in (self._x, self._y, self._groups, self._weight, self._inverse):
            array.flags.writeable = False

    @property
    def weight(self):
        """Read-only view of the original fitted coefficients."""
        return self._weight.view()

    @property
    def bytes(self):
        """Owned array payload, including the group IDs, excluding workspace."""
        return sum(
            a.nbytes
            for a in (self._x, self._y, self._groups, self._weight, self._inverse)
        )

    def edit(self, rows, values):
        """Delete one entire group or replace its labels in the original fit."""
        if (
            not _vector(rows, np.int64)
            or not len(rows)
            or (rows < 0).any()
            or (rows >= len(self._y)).any()
            or not np.array_equal(
                rows, np.flatnonzero(self._groups == self._groups[rows[0]])
            )
        ):
            raise ValueError("Expected sorted global indices of exactly one full group")
        if values is not None:
            _labels(values, len(rows))
            if np.array_equal(values, self._y[rows]):
                return self._weight.copy()
        elif len(rows) == len(self._y):
            return np.zeros_like(self._weight)

        a = self._inverse
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if values is None:
                # The correction enforces zero dual entries on the deleted
                # rows while leaving the retained equations unchanged.
                dual = a @ self._y
                correction = np.linalg.solve(a[np.ix_(rows, rows)], dual[rows])
                dual -= a[:, rows] @ correction
                dual[rows] = 0
            else:
                labels = self._y.copy()
                labels[rows] = values
                dual = a @ labels
            return _project(self._x, dual)
