"""Independent polar rotation, bisector projection and readout replay."""

from itertools import product
from math import sqrt

import numpy as np

ANGLE = np.pi / 32
MARGIN = 0.0005
JITTER = np.array([(0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)])


def _rotate(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    x, y = v[..., 0], v[..., 1]
    return np.stack((c * x - s * y, s * x + c * y), -1)


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _dot(a, b):
    return (a * b).sum(-1)


def _dynamics(rows):
    old, other, _, _, ri, hi, steps, phase = rows.T
    r = np.array([1 / 4, 3 / 4, 15 / 16])[ri]
    s = np.sqrt(1 - r * r)
    raw = np.tile(np.eye(2), (len(rows), 1, 1))
    raw[:, 1] = np.column_stack((r, s))
    # The nearest proper rotation maximizes (1+s) cos(t) + r sin(t).
    # Its first row points clockwise by t.
    polar = _rotate(np.eye(2), -np.arctan2(r, 1 + s)[:, None])
    axes = np.stack((raw, polar))
    # The equal/opposite sign pairs are eigenvectors of Q Q'. Therefore
    # the normalized inverse image also equals the normalized signed sum.
    direction = axes[:, :, 0] * old[:, None] + axes[:, :, 1] * other[:, None]
    state = np.zeros_like(axes)
    state[..., 0] = (
        direction * (sqrt(2) * (hi + 1) / (64 * _norm(direction)))[..., None]
    )
    state[..., 0, 1] = 1
    for t in range(5):
        active = steps > t
        phi = (2 * phase[active] + 1 + 2 * t) * np.pi / 16
        k = np.column_stack((np.cos(phi), np.sin(phi))) / sqrt(1.000001)
        update = 0.98 * (np.eye(2) - 0.5 * k[:, :, None] * k[:, None, :])
        state[:, active] = update @ state[:, active]
    cap = 0.05 * np.minimum(0.98**steps, np.linalg.norm(state, axis=(2, 3)).min(0))
    return axes, state, cap


def _project(normal, base, angle):
    """Project onto a translated wedge in the bisector coordinate system."""
    u, v = normal[..., 0, :], normal[..., 1, :]
    orient = np.sign(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])
    # The two outermost normals span less than pi. Every interior unit
    # normal is their positive combination with coefficient sum >= 1.
    u, v = _rotate(u, -orient * angle), _rotate(v, orient * angle)
    a, b = _norm(u + v) / 2, _norm(u - v) / 2
    e, p = (u + v) / (2 * a[..., None]), (u - v) / (2 * b[..., None])
    x, y = _dot(base, e) - MARGIN / a, _dot(base, p)
    # In these coordinates feasibility is a*x >= b*abs(y). Outside, the
    # nearest point lies on the ray (b, sign(y)*a), including its origin.
    outside = a * x < b * abs(y)
    length = np.maximum(0, b * x + a * abs(y))
    dx = np.where(outside, b * length - x, 0)
    dy = np.where(outside, np.sign(y) * a * length - y, 0)
    z = dx[..., None] * e + dy[..., None] * p
    # Verify dual nonnegativity and complementarity at both outer normals
    # and primal feasibility on all queried directions, including the center.
    result = base + z
    mu, mv = (dx / a + dy / b) / 2, (dx / a - dy / b) / 2
    error = max(
        0.0,
        -mu.min(),
        -mv.min(),
        abs(mu * (_dot(u, result) - MARGIN)).max(),
        abs(mv * (_dot(v, result) - MARGIN)).max(),
        *(
            MARGIN - _dot(_rotate(normal, t), result[..., None, :]).min()
            for t in (-angle, 0, angle)
        ),
    )
    return z, float(error)


def _replay(rows):
    axes, state, cap = _dynamics(rows)
    goal = rows[:, [3, 1]]
    signed = axes * goal[..., None]
    base = state[..., 0]
    center, e0 = _project(signed, base, 0)
    robust, e1 = _project(signed, base, ANGLE)
    ok = _norm(center) <= cap + 1e-12
    safe = _norm(robust) <= cap + 1e-12
    if (safe & ~ok).any():
        raise ArithmeticError("Robust feasible set cannot exceed the center set")
    center = np.where(ok[..., None], center, 0)
    robust = np.where(safe[..., None], robust, center)
    possible = np.stack((ok, safe), axis=1).reshape(4, len(rows))
    offsets = np.stack((np.zeros_like(base), center, robust), axis=1)
    query = _rotate(axes[:, None], ANGLE * JITTER[None, :, None])
    read = np.einsum("ftnad,fpnd->fptna", query, base[:, None] + offsets)
    scores = np.empty((7, 5, len(rows), 2))
    scores[:6] = read.reshape(6, 5, len(rows), 2) / sqrt(2.000002)
    scores[6] = goal
    return {
        "axes": axes,
        "state": state,
        "cap": cap,
        "possible": possible,
        "z": offsets[:, 1:].reshape(4, len(rows), 2),
        "scores": scores,
        "restored": scores[[0, 0, 3, 3]],
    }, max(e0, e1)


def _check(raw, rows):
    reference, kkt = _replay(rows)
    errors = {"maxKKTError": kkt}
    for field, expected in reference.items():
        actual = raw.get(field)
        if (
            not isinstance(actual, np.ndarray)
            or actual.shape != expected.shape
            or actual.dtype != expected.dtype
            or not np.isfinite(actual).all()
        ):
            raise ValueError(f"Invalid field {field}")
        if field == "possible":
            if not np.array_equal(actual, expected):
                raise ValueError("Feasibility changed before fallback")
            continue
        if field in ("scores", "restored") and not np.array_equal(
            actual > 0, expected > 0
        ):
            raise ValueError("A relay decision changed")
        errors[f"max{field.capitalize()}Error"] = float(abs(actual - expected).max())
    errors["maxBoundExcess"] = float(max(0, (_norm(raw["z"]) - raw["cap"]).max()))
    errors["maxRollbackError"] = float(
        abs(raw["restored"] - raw["scores"][[0, 0, 3, 3]]).max()
    )
    if max(errors.values()) > 1e-9:
        raise ValueError("Address frame, edit or rollback failed verification")
    return {"reproduced": True, **errors}


def verify(raw):
    signs = (-1, 1)
    grid = product(signs, signs, (0,), signs, range(3), range(3), (0, 2, 5), range(8))
    rows = np.array(list(grid), dtype=np.int64)
    saved = raw.get("rows")
    if (
        not isinstance(saved, np.ndarray)
        or saved.dtype != np.int64
        or not np.array_equal(saved, rows)
    ):
        raise ValueError("Expected the ordered frame grid")
    return _check(raw, rows)
