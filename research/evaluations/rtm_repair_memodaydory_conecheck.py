"""Certify early and late sign reachability on fixed binary64 relay states."""

from fractions import Fraction
from itertools import product

import numpy as np


def _exact(vector):
    return tuple(Fraction.from_float(float(x)) for x in vector)


def _dot(x, y):
    return x[0] * y[0] + x[1] * y[1]


def _minimum(normals, rhs):
    """Squared distance to the closed half-space intersection N z >= rhs.

    The dual maximizes 2 rhs' w - w' N N' w for nonnegative w. The normal
    rows are independent. The primal is strictly feasible and the strictly
    concave dual optimum is either its stationary point or on a boundary ray.
    """
    a, b = normals
    u, v = rhs
    aa, ab, bb = _dot(a, a), _dot(a, b), _dot(b, b)
    determinant = aa * bb - ab * ab
    if determinant <= 0:
        raise ValueError("Singular relay normals")
    x = (bb * u - ab * v) / determinant
    y = (aa * v - ab * u) / determinant
    if x >= 0 and y >= 0:
        return x * u + y * v
    return max(max(0, u) ** 2 / aa, max(0, v) ** 2 / bb)


def _certify(normals, rhs, cap, reachable, witness):
    z = _exact(witness)
    budget = Fraction.from_float(float(cap)) ** 2
    if reachable:
        if _dot(z, z) > budget:
            raise ValueError("Witness exceeds the recorded norm cap")
        if any(_dot(g, z) <= h for g, h in zip(normals, rhs, strict=True)):
            raise ValueError("Witness does not give two strictly positive margins")
    else:
        if any(z):
            raise ValueError("Unexpected witness for an unreachable pair")
        if _minimum(normals, rhs) <= budget:
            raise ValueError("No strict exclusion certificate for the closed cone")


def _row(axes, state, signs, transport, cap, late, witness, early, before):
    # Convert before any multiplication or summation. In particular, a rounded
    # FP64 matrix product can misclassify a small positive margin as zero.
    normals = tuple(
        tuple(int(s) * x for x in _exact(axis))
        for s, axis in zip(signs, axes, strict=True)
    )
    base = _exact(state[:, 0])
    rhs = tuple(-_dot(g, base) for g in normals)
    _certify(normals, rhs, cap, late, witness)
    columns = tuple(map(_exact, transport.T))
    moved = tuple(tuple(_dot(g, col) for col in columns) for g in normals)
    # Both readouts depend on column 0 alone. Every full-matrix edit has
    # Frobenius norm at least that of this column, and zeroing column 1
    # attains that lower bound without altering either readout.
    _certify(moved, rhs, 0.05, early, before)


def _physics(rows):
    old, other, _, _, ri, hi, steps, angle = rows.T
    r = np.array([0.0, 0.5, 0.875])[ri]
    axes = np.zeros((len(rows), 2, 2))
    axes[:, 0, 0] = 1
    axes[:, 1, 0] = r
    axes[:, 1, 1] = np.sqrt(1 - r * r)
    readings = np.ones_like(axes)
    readings[:, :, 0] = np.column_stack((old, other)) * ((hi + 1) / 80)[:, None]
    initial = np.linalg.solve(axes, readings)
    if np.any(np.linalg.norm(initial, axis=(1, 2)) < 1):
        raise ArithmeticError("Initial state cannot support the early cap")
    key = np.column_stack((np.cos(angle * np.pi / 8), np.sin(angle * np.pi / 8)))
    key /= np.sqrt((key * key).sum(1, keepdims=True) + 1e-6)
    update = 0.98 * (np.eye(2) - 0.5 * key[:, :, None] * key[:, None, :])
    state = initial.copy()
    transport = np.tile(np.eye(2), (len(rows), 1, 1))
    for t in range(4):
        active = steps > t
        state[active] = update[active] @ state[active]
        transport[active] = update[active] @ transport[active]
    cap = 0.05 * np.minimum(0.98**steps, np.linalg.norm(state, axis=(1, 2)))
    return axes, initial, state, transport, cap


def _layout(raw):
    signs = (-1, 1)
    grid = product(signs, signs, (0,), signs, range(3), range(3), (0, 1, 4), range(8))
    rows = np.array(list(grid), dtype=np.int64)
    n = len(rows)
    for name, shape, dtype in (
        ("rows", (n, 8), np.int64),
        ("axes", (n, 2, 2), np.float64),
        ("state", (n, 2, 2), np.float64),
        ("transport", (n, 2, 2), np.float64),
        ("cap", (n,), np.float64),
        ("reachable", (n,), np.bool_),
        ("witness", (n, 2), np.float64),
        ("early", (n,), np.bool_),
        ("earlyWitness", (n, 2), np.float64),
    ):
        arr = raw.get(name)
        if (
            not isinstance(arr, np.ndarray)
            or arr.dtype != dtype
            or arr.shape != shape
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"Invalid field {name}")
    if not np.array_equal(raw["rows"], rows):
        raise ValueError("Missing or reordered relay geometry")
    return rows


def verify(raw):
    """Replay the floating-point dynamics, then prove both labels exactly."""
    rows = _layout(raw)
    axes, initial, state, transport, cap = _physics(rows)
    errors = {
        "maxAxesError": float(abs(raw["axes"] - axes).max()),
        "maxStateError": float(abs(raw["state"] - state).max()),
        "maxTransportError": float(abs(raw["transport"] - transport).max()),
        "maxCapError": float(abs(raw["cap"] - cap).max()),
        "maxReplayError": float(abs(raw["transport"] @ initial - raw["state"]).max()),
    }
    if max(errors.values()) > 1e-12:
        raise ValueError("Inconsistent relay geometry, budget or transport")
    for i, row in enumerate(rows):
        try:
            _row(
                raw["axes"][i],
                raw["state"][i],
                (row[3], row[1]),
                raw["transport"][i],
                raw["cap"][i],
                raw["reachable"][i],
                raw["witness"][i],
                raw["early"][i],
                raw["earlyWitness"][i],
            )
        except ValueError as e:
            raise ValueError(f"Relay certificate {i}: {e}") from e
    return {"reproduced": True, "earlyExact": True, "lateExact": True, **errors}
