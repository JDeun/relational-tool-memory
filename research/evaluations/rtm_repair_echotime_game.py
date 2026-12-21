"""Small positive zero-sum games solved by a simplex tableau and pricing."""

import numpy as np

TOL = 1e-12


def matrix_game(payoff):
    """Solve max min of a positive m by n game (row maximizes).

    The column player's scaled problem maximizes 1'y with P y <= 1.
    The dual shadow prices give the scaled row strategy.
    """
    p = np.asarray(payoff, dtype=float)
    if p.ndim != 2 or not p.size or (p <= 0).any() or not np.isfinite(p).all():
        raise ValueError("Expected a finite positive matrix")
    m, n = p.shape
    tableau = np.zeros((m + 1, n + m + 1))
    tableau[:m] = np.column_stack([p, np.eye(m), np.ones(m)])
    tableau[m, :n] = -1.0
    basis = np.arange(n, n + m)
    for _ in range(10000):
        improving = np.flatnonzero(tableau[m, :-1] < -1e-13)
        if not len(improving):
            y = np.zeros(n + m)
            y[basis] = tableau[:m, -1]
            a = np.maximum(0, tableau[m, n:-1])
            b = np.maximum(0, y[:n])
            a /= a.sum()
            b /= b.sum()
            if (
                not np.isfinite(a).all()
                or not np.isfinite(b).all()
                or (p @ b).max() - (a @ p).min() > 2e-11
            ):
                raise ArithmeticError("Failed restricted game")
            return a, b
        j = improving[0]
        ok = np.flatnonzero(tableau[:m, j] > 1e-13)
        if not len(ok):
            raise ArithmeticError("Unexpected unbounded game")
        ratio = tableau[ok, -1] / tableau[ok, j]
        tied = ok[ratio <= ratio.min() + 1e-14]
        i = tied[basis[tied].argmin()]
        pivot = tableau[i].copy() / tableau[i, j]
        tableau -= tableau[:, j, None] * pivot
        tableau[i] = pivot
        basis[i] = j
    raise ArithmeticError("Failed to converge")


def price(coef, prior, limit):
    """Best single action, including every observable signal response."""
    signed = np.einsum("j,jatz->atz", prior, coef[:, :limit])
    value = np.abs(signed).sum((1, 2))
    a = int(np.flatnonzero(value >= value.max() - TOL)[0])
    v = np.where(signed[a] >= -TOL, 1.0, -1.0)
    reward = 0.5 + np.einsum("jtz,tz->j", coef[:, a], v) / 16
    return a, v, reward


def solve(coef, method):
    if (
        coef.shape != (8, 23, 8, 2)
        or method not in range(4)
        or not np.isfinite(coef).all()
    ):
        raise ValueError("Expected eight boundaries and 23 one-call actions")
    prior = np.eye(8)[-1] if method == 0 else np.full(8, 1 / 8)
    limit = 9 if method == 2 else 23
    pool = []
    rows = []
    for _ in range(256):
        a, v, y = price(coef, prior, limit)
        if method < 2:
            pool.append((a, v))
            rows.append(y)
            mix = np.ones(1)
            break
        if rows and y @ prior - (mix @ np.asarray(rows)).min() <= 2e-11:
            break
        pool.append((a, v))
        rows.append(y)
        mix, prior = matrix_game(rows)
    else:
        raise ArithmeticError("Response generation did not converge")
    mass = np.zeros(23)
    signed = np.zeros((23, 8, 2))
    for w, (a, v) in zip(mix, pool, strict=True):
        mass[a] += w
        signed[a] += w * v
    return mass, signed, prior, (mix @ np.asarray(rows)).min()
