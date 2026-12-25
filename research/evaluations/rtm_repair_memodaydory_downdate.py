"""Non-cumulative row deletions and label replacements for unit ridge fits."""

import numpy as np


def _vector(values, dtype):
    return (
        isinstance(values, np.ndarray)
        and not np.ma.isMaskedArray(values)
        and values.ndim == 1
        and values.dtype == dtype
    )


def _signed(values, size):
    if (
        not _vector(values, np.float64)
        or len(values) != size
        or not ((values == 1.0) | (values == -1.0)).all()
    ):
        raise ValueError("Expected a matching float64 vector of signed labels")


def _coefficients(x, dual):
    weight = (x.T @ dual).astype(np.float32)
    if not np.isfinite(weight).all():
        raise ArithmeticError("Nonfinite ridge coefficients")
    return weight


class Bank:
    """Keep one immutable training fit and one observation-space matrix.

    The gram method solves the edited system directly. The inverse method
    uses the original inverse for label changes and its deleted principal
    block for removals. No feature-space matrix is needed.
    """

    __slots__ = ("_a0", "_matrix", "_method", "_weight", "_x", "_y")

    def __init__(self, x, y, method):
        if not isinstance(method, str) or method not in ("gram", "inverse"):
            raise ValueError("Expected gram or inverse")
        if (
            not isinstance(x, np.ndarray)
            or np.ma.isMaskedArray(x)
            or x.ndim != 2
            or not x.size
            or x.dtype != np.float64
            or not x.flags.c_contiguous
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected a finite nonempty C-order float64 design matrix")
        n = len(x)
        _signed(y, n)
        self._method = method
        self._x = np.array(x, order="C", copy=True)
        self._y = np.array(y, order="C", copy=True)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            gram = self._x @ self._x.T
            gram.flat[:: n + 1] += 1.0
            self._a0 = np.linalg.solve(gram, self._y).copy()
            self._weight = _coefficients(self._x, self._a0)
            self._matrix = (
                gram if method == "gram" else np.linalg.solve(gram, np.eye(n)).copy()
            )
        if not np.isfinite(self._matrix).all():
            raise ArithmeticError("Nonfinite ridge cache")
        for array in (self._x, self._y, self._a0, self._matrix, self._weight):
            array.flags.writeable = False

    @property
    def weight(self):
        """Read-only view of the original FP32 coefficients."""
        return self._weight.view()

    @property
    def bytes(self):
        """Owned array payload in bytes, excluding transient solve workspace."""
        return sum(
            a.nbytes for a in (self._x, self._y, self._a0, self._matrix, self._weight)
        )

    def edit(self, rows, values):
        """Return fresh FP32 coefficients for an edit of the original data.

        rows must be an increasing int64 vector. Supply float64 ±1 labels
        to replace those rows' responses, or None to delete the rows.
        """
        if (
            not _vector(rows, np.int64)
            or (rows < 0).any()
            or (rows >= len(self._y)).any()
            or (rows[1:] <= rows[:-1]).any()
        ):
            raise ValueError("Expected strictly increasing in-range int64 rows")
        if values is not None:
            _signed(values, len(rows))
        if not len(rows) or (
            values is not None and np.array_equal(values, self._y[rows])
        ):
            return self._weight.copy()
        if values is None and len(rows) == len(self._y):
            return np.zeros_like(self._weight)

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if self._method == "gram":
                if values is None:
                    keep = np.ones(len(self._y), dtype=bool)
                    keep[rows] = False
                    dual = np.zeros_like(self._a0)
                    dual[keep] = np.linalg.solve(
                        self._matrix[np.ix_(keep, keep)], self._y[keep]
                    )
                else:
                    labels = self._y.copy()
                    labels[rows] = values
                    dual = np.linalg.solve(self._matrix, labels)
            elif values is None:
                # Remove the contribution needed to enforce alpha[rows] = 0.
                # The retained equations still have their original right side.
                block = self._matrix[np.ix_(rows, rows)]
                correction = np.linalg.solve(block, self._a0[rows])
                dual = self._a0 - self._matrix[:, rows] @ correction
                dual[rows] = 0.0
            else:
                dual = self._a0 + self._matrix[:, rows] @ (values - self._y[rows])
            return _coefficients(self._x, dual)
