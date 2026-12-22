"""R7715. Independently refit the four bilinear controls by augmented least squares."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _ROWS, _WORLDS, _values

_EPS = 1e-12
_MASK = np.array([i % 3 == j % 3 for i, j in np.ndindex(6, 6)])


def _design(signals):
    x = _values(signals, (4, 1024, 2, 6))
    left, right = (0.5 * np.tanh(16 * x)).transpose(2, 0, 1, 3)
    right = right * (1 - 2 * _ROWS[:, 4, None])
    return (left[..., :, None] * right[..., None, :]).reshape(4096, 36)


def _truth():
    _, _, lf, rf, rev = _ROWS.T
    return np.stack([1 - 2 * (lf ^ a ^ rf ^ b ^ rev) for a, b in _WORLDS])


def _ridge(x, target):
    n = x.shape[1]
    design = np.vstack([x, np.sqrt(0.1) * np.eye(n)])
    values = np.vstack([target, np.zeros((n, target.shape[1]))])
    coef, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank != n or not np.isfinite(coef).all():
        raise ArithmeticError("Invalid augmented least-squares fit")
    return coef


def _kernels(old):
    x = _design(_values(old["signals"], (4, 2, 1024, 2, 6))[:, 0])
    g = _values(old["logits"], (4, 19, 1024, 2))[:, :3]
    both, left, right = (g[..., 0] - g[..., 1]).transpose(1, 0, 2)
    off = _values(old["off"], (1024, 2))
    target = both - left - right + (off[:, 0] - off[:, 1])
    values = np.column_stack((target.ravel(), _truth().ravel()))
    w = np.zeros((4, 36))
    w[:2] = _ridge(x, values).T
    w[2, _MASK] = w[0, _MASK]
    w[3, _MASK] = _ridge(x[:, _MASK], values[:, :1]).ravel()
    return w


def _choices(derived, saved):
    np.testing.assert_allclose(saved, derived, rtol=0, atol=1e-8)
    first = np.where(abs(derived) <= _EPS, 0, np.sign(derived))
    other = np.where(abs(saved) <= _EPS, 0, np.sign(saved))
    changed = first != other
    # A fitted value exactly at a half-credit boundary can cross it under
    # a different linear solver. Never permit a reversal of signed choices.
    if changed.any():
        a, b = derived[changed], saved[changed]
        if (
            (a * b < 0)
            | (abs(abs(a) - _EPS) > _EPS / 4)
            | (abs(abs(b) - _EPS) > _EPS / 4)
        ).any():
            raise AssertionError("Choice mismatch outside the rounding boundary")
        first[changed] = other[changed]
    return first.astype(np.int8)


def verify(oldraw, raw, z, y):
    if len(oldraw) != 2 or len(raw) != 2:
        raise ValueError("Expected two backbones per panel")
    kernel = _values(z["kernel"], (2, 4, 6, 6)).reshape(2, 4, 36)
    margin = _values(z["margin"], (2, 4, 1024, 4))
    vote = np.empty(margin.shape, np.int8)
    for m, (train, test) in enumerate(zip(oldraw, raw, strict=True)):
        w = _kernels(train)
        np.testing.assert_allclose(kernel[m], w, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(kernel[m, 2:, ~_MASK], 0)
        np.testing.assert_array_equal(kernel[m, 2, _MASK], kernel[m, 0, _MASK])
        x = _design(test["signals"])
        # Verify the stored margin against the stored coefficients as well.
        # This prevents treating an altered threshold decision as solver noise.
        replay = x @ kernel[m].T
        scale = 1 + abs(x) @ abs(kernel[m].T)
        if np.any(
            abs(replay - margin[m].reshape(4096, 4)) > 96 * np.finfo(float).eps * scale
        ):
            raise AssertionError("Stored coefficients and margins disagree")
        independent = (x @ w.T).reshape(4, 1024, 4)
        vote[m] = _choices(independent, margin[m])
    points = 1 + vote * _truth()[None, :, :, None]
    result = {
        "overall": points.mean((1, 2)) / 2,
        "groups": points.reshape(2, 4, 16, 64, 4).mean((1, 3)) / 2,
    }
    np.testing.assert_array_equal(result["groups"].mean(1), result["overall"])
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memofactor_data as old
    import rtm_repair_memokernel_policy as p
    import rtm_repair_memopolar_data as src

    oldraw = [
        p.io.load(old.file(n, m), p.PINS[n]) for n, m in enumerate(old.MODELS, 7687)
    ]
    raw = [p.io.load(src.file(n, m), p.PINS[n]) for n, m in enumerate(src.MODELS, 7705)]
    z = p.io.load(p.file(7713, "policy"), p.PINS[7713])
    y = p.io.load(p.file(7714, "score"), p.PINS[7714])
    return {
        "run": 7715,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7687, 7688, 7705, 7706, 7713, 7714)],
        "layout": "Refit 36- and 12-term ridge regressions with augmented least squares, recompute held-out margins, and verify all family and overall scores.",
    }, verify(oldraw, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memokernel_policy as p

    p.io.save(p.file(7715, "verify"), *report())
