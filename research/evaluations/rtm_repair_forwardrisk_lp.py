"""Deterministic primal simplex for bounded, strictly slack-feasible programs."""

import numpy as np

_PIVOT_EPS = 1e-12
_CERT_EPS = 1e-9


def _basis(c, A, b):
    m, n = A.shape
    # Last column is the basic solution. The last row holds negative
    # reduced costs and the objective. Initial basics are all slacks.
    table = np.zeros((m + 1, n + m + 1))
    table[:m, :n] = A
    table[:m, n:-1] = np.eye(m)
    table[:m, -1] = b
    table[m, :n] = -c
    basis = n + np.arange(m)
    work = np.empty_like(table)

    for _ in range(50 * (m + n) + 100):
        improving = np.flatnonzero(table[m, :-1] < -_PIVOT_EPS)
        if not improving.size:
            return basis
        # Bland's rule chooses the least variable index, including slacks.
        col = improving[0]
        candidates = np.flatnonzero(table[:m, col] > _PIVOT_EPS)
        if not candidates.size:
            raise ValueError("Unbounded objective or no stable pivot")
        ratios = np.maximum(table[candidates, -1], 0) / table[candidates, col]
        tied = candidates[ratios == ratios.min()]
        row = tied[basis[tied].argmin()]

        factors = table[:, col].copy()
        table[row] /= factors[row]
        factors[row] = 0
        np.multiply(factors[:, None], table[row], out=work)
        table -= work
        table[:, col] = 0
        table[row, col] = 1
        basis[row] = col
    raise ValueError("Simplex iteration limit reached")


def _certificate(c, A, b, basis):
    # Re-solve the tight rows in the original inputs, independent of
    # round-off in the pivot history. Nonbasic primal and duals are zero.
    m, n = A.shape
    basic = np.zeros(n + m, dtype=bool)
    basic[basis] = True
    variables = basic[:n]
    tight = ~basic[n:]
    x, y = np.zeros(n), np.zeros(m)
    if variables.any():
        square = A[np.ix_(tight, variables)]
        x[variables] = np.linalg.solve(square, b[tight])
        y[tight] = np.linalg.solve(square.T, c[variables])
    # Remove tiny negative residuals, then verify the returned values.
    if min(x.min(), y.min()) < -_CERT_EPS:
        raise ValueError("Negative basic value")
    x = np.maximum(x, 0)
    y = np.maximum(y, 0)
    gap = abs(b @ y - c @ x)
    if not (
        np.isfinite(x).all()
        and np.isfinite(y).all()
        and (A @ x - b <= _CERT_EPS).all()
        and (c - A.T @ y <= _CERT_EPS).all()
        and gap <= _CERT_EPS
    ):
        raise ValueError("Primal or dual infeasibility or excessive duality gap")
    return x, y


def solve(c, A, b):
    """Maximize c @ x for A @ x <= b, x >= 0 and b > 0. Return x and dual y."""
    inputs = tuple(map(np.asarray, (c, A, b)))
    if not all(z.dtype.kind in "iuf" and np.isfinite(z).all() for z in inputs):
        raise ValueError("Expected finite real coefficients")
    c, A, b = (z.astype(float, copy=False) for z in inputs)
    if (
        c.ndim != 1
        or b.ndim != 1
        or c.size == 0
        or b.size == 0
        or A.shape != (b.size, c.size)
        or (b <= 0).any()
    ):
        raise ValueError(
            "Expected nonempty c, A, b with conforming dimensions and b > 0"
        )
    if ((c > 0) & (A <= 0).all(0)).any():
        raise ValueError("Unbounded objective")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _certificate(c, A, b, _basis(c, A, b))
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        raise ValueError("No stable primal-dual certificate") from error
