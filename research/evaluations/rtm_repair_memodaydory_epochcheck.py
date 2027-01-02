"""Replay both relay columns and certify the candidate edit via its convex dual."""

from itertools import product
from math import sqrt

import numpy as np

TOL = 1e-9


def _dual(normal, rhs):
    """Minimize ||z||²/2 given normal @ z >= rhs, independently of primal cases."""
    gram = normal @ normal.transpose(0, 2, 1)

    # Eliminate multiplier 0 exactly. The resulting concave dual has a
    # decreasing derivative in multiplier 1 since the normals are independent.
    def first(second):
        return np.maximum(0, (rhs[:, 0] - gram[:, 0, 1] * second) / gram[:, 0, 0])

    low = np.zeros(len(rhs))
    # At the optimum lambda.T @ gram @ lambda == rhs.T @ lambda.
    high = 1 + np.linalg.norm(rhs, axis=1) / np.linalg.eigvalsh(gram)[:, 0]
    for _ in range(60):
        mid = (low + high) / 2
        slope = rhs[:, 1] - gram[:, 1, 0] * first(mid) - gram[:, 1, 1] * mid
        low, high = np.where(slope > 0, mid, low), np.where(slope > 0, high, mid)
    weight = np.column_stack((first(low), low))
    edit = np.einsum("ni,nij->nj", weight, normal)
    slack = np.einsum("nij,nj->ni", normal, edit) - rhs
    error = max(-slack.min(), -weight.min(), abs(slack * weight).max())
    return edit, float(error)


def _replay(rows):
    old, other, _, desired, ri, hi, steps, angle = rows.T
    r = np.array([0, 0.5, 0.875])[ri]
    a = np.tile([1.0, 0.0], (len(r), 1))
    b = np.column_stack((r, np.sqrt(1 - r * r)))
    address = np.stack((a, b), axis=1)
    target = np.column_stack((desired, other))
    prior = np.ones_like(address)
    prior[:, :, 0] = np.column_stack((old, other)) * ((hi + 1) / 80)[:, None]
    initial = np.linalg.solve(address, prior)
    protect = np.eye(2) - b[:, :, None] * b[:, None, :]
    direction = protect[:, :, 0] / np.linalg.norm(protect[:, :, 0], axis=1)[:, None]
    key = np.column_stack((np.cos(angle * np.pi / 8), np.sin(angle * np.pi / 8)))
    key /= np.sqrt((key * key).sum(1, keepdims=True) + 1e-6)
    transition = 0.98 * (np.eye(2) - 0.5 * key[:, :, None] * key[:, None, :])

    # Evolve complete states. The retained edit only undergoes time decay,
    # whereas the repeatedly projected edit also passes through key updates.
    base = initial.copy()
    repeat = initial.copy()
    repeat[:, :, 0] += direction * (0.05 * desired * (desired != old))[:, None]
    retain = repeat.copy()
    for t in range(4):
        use = steps > t
        after = transition[use] @ base[use]
        repeat[use] = after + protect[use] @ (transition[use] @ repeat[use] - after)
        retain[use] = after + 0.98 * (retain[use] - base[use])
        base[use] = after

    cap = 0.05 * np.minimum(0.98**steps, np.linalg.norm(base, axis=(1, 2)))
    mismatch = (base[:, 0, 0] > 0) != (desired > 0)
    delayed = direction * (desired * mismatch * cap)[:, None]
    normal = target[:, :, None] * address
    rhs = 0.0005 - (normal @ base)[:, :, 0]
    minimum, kkt = _dual(normal, rhs)
    feasible = np.linalg.norm(minimum, axis=1) <= cap + 1e-12
    joint = np.where(feasible[:, None], minimum, delayed)
    edits = np.stack((delayed, joint))
    states = np.stack((base, repeat, retain, base, base))
    states[3:, :, :, 0] += edits
    scores = (address @ states)[..., 0] / sqrt(2.000002)
    scores = np.concatenate((scores, target[None]))
    return scores, edits, feasible, cap, kkt


def verify(arrays):
    """Verify the synthetic grid, numerical replay, decisions and full withdrawal."""
    signs = (-1, 1)
    grid = product(signs, signs, (0,), signs, range(3), range(3), (0, 1, 4), range(8))
    rows = np.array(list(grid), dtype=np.int64)
    n = len(rows)
    for name, shape, dtype in (
        ("rows", rows.shape, np.int64),
        ("scores", (6, n, 2), np.float64),
        ("restored", (n, 2), np.float64),
        ("edits", (2, n, 2), np.float64),
        ("feasible", (n,), np.bool_),
    ):
        value = arrays.get(name)
        if (
            not isinstance(value, np.ndarray)
            or value.shape != shape
            or value.dtype != dtype
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid synthetic field {name}")
    if not np.array_equal(rows, arrays["rows"]):
        raise ValueError("Missing or reordered geometries")
    scores, edits, feasible, cap, kkt = _replay(rows)
    read, z, restored = arrays["scores"], arrays["edits"], arrays["restored"]
    if not np.array_equal(feasible, arrays["feasible"]):
        raise ValueError("Joint feasibility differs from the dual solution")
    if not np.array_equal(scores > 0, read > 0) or not np.array_equal(
        scores[0] > 0, restored > 0
    ):
        raise ValueError("A relay decision changed")
    errors = {
        "maxKKTError": kkt,
        "maxScoreError": float(abs(read - scores).max()),
        "maxEditError": float(abs(z - edits).max()),
        "maxRestoreError": float(abs(restored - scores[0]).max()),
        "maxRollbackError": float(abs(restored - read[0]).max()),
        "maxNeighborError": float(abs(read[1:4, :, 1] - read[0, :, 1]).max()),
        "maxBoundExcess": float(max(0, (np.linalg.norm(z, axis=2) - cap).max())),
    }
    if max(errors.values()) > TOL:
        raise ValueError("Synthetic relay state or edit differs from the replay")
    return {"reproduced": True, **errors}
