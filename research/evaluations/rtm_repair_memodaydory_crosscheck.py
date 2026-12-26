"""Independent float64 replay of held-context interaction kernels."""

import numpy as np


def _solve(h, target, penalty):
    """Projected accelerated iterations, polishing candidate faces by exact solves."""
    upper = np.linalg.eigvalsh(h)[-1]
    ratio = np.sqrt(penalty / upper)
    momentum = (1 - ratio) / (1 + ratio)
    tolerance = 1e-11 * max(1.0, np.abs(target).max())
    last = point = np.zeros_like(target)
    previous = None
    for _ in range(5000):
        step = np.maximum(point + (target - h @ point) / upper, 0.0)
        active = step > 0
        if not np.array_equal(active, previous):
            previous = active
            trial = np.zeros_like(target)
            if active.any():
                trial[active] = np.linalg.solve(
                    h[np.ix_(active, active)], target[active]
                )
            slack = h @ trial - target
            if (trial >= 0).all() and (slack[~active] >= -tolerance).all():
                return trial
        point = step + momentum * (step - last)
        last = step
    raise ArithmeticError("Unable to certify a nonnegative dual solution")


def _blocks(features, train):
    """Compute each rectangular kernel without constructing the outer products."""
    width = features.shape[1] // 2
    u, r = features[:, :width], features[:, width:-1]
    query = (u[::2] + u[1::2]) / 2 - u[train].mean(axis=0)
    length = np.linalg.norm(query, axis=1, keepdims=True)
    if (length <= 1e-12).any():
        raise ValueError("Undefined centered pair direction")
    q = np.repeat(query / length, 2, axis=0)
    drop = 1.0 + u @ u[train].T
    relation = r @ r[train].T
    cross = relation * (q @ q[train].T)
    return drop + relation, drop + (relation + cross) / 2, drop


def check(raw, y, group, arrays):
    """Reconstruct all nine variants and their unclipped and deployed corrections."""
    y, group = np.asarray(y), np.asarray(group)
    if (
        y.shape != (64,)
        or not np.isin(y, (0, 1)).all()
        or group.shape != (64,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
        or not np.array_equal(group[::2], group[1::2])
    ):
        raise ValueError("Expected eight groups of four adjacent binary answer pairs")
    if raw["pre"].ndim != 2 or raw["pre"].shape[1] < 4:
        raise ValueError("Missing rank-four writer inputs")
    d = raw["pre"].shape[1]
    x, z, jac, base, norm = (
        np.asarray(raw[key], np.float64) for key in ("x", "z", "pre", "base", "norm")
    )
    if (
        x.shape != (64, 2 * d + 1)
        or z.shape != x.shape
        or jac.shape != (64, d)
        or base.shape != (64,)
        or norm.shape != (64,)
        or (norm <= 0).any()
        or not all(np.isfinite(v).all() for v in (x, z, jac, base, norm))
        or not (x[:, -1] == 1).all()
        or not (z[:, -1] == 1).all()
    ):
        raise ValueError("Invalid training features, gradients or state norms")
    shape = (3, 3, 64)
    outputs = {
        "scores": np.empty(shape),
        "norm": np.zeros(shape),
        "scale": np.ones(shape),
    }
    for key in outputs:
        a = arrays[key]
        if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f"Malformed {key} array")
    if (
        (arrays["norm"] < 0).any()
        or (arrays["scale"] < 0).any()
        or (arrays["scale"] > 1).any()
        or (arrays["norm"][:2] != 0).any()
        or (arrays["scale"][:2] != 1).any()
    ):
        raise ValueError("Invalid correction norm or clipping scale")

    worst = 0.0
    for omitted in range(8):
        train = np.flatnonzero(group != omitted)
        held = np.flatnonzero(group == omitted)
        signs = 2 * y[train].astype(float) - 1
        target = 2 - signs * base[train]
        _, values, vt = np.linalg.svd(jac[train], full_matrices=False)
        if values[3] <= np.finfo(float).eps * max(56, d) * values[0]:
            raise ValueError("Training gradients have fewer than four directions")
        projected = jac @ vt[:4].T
        direct = np.ones((64, 1))
        xblocks, zblocks = _blocks(x, train), _blocks(z, train)
        for path, blocks in enumerate((xblocks, zblocks, xblocks)):
            g = projected if path == 2 else direct
            signed = g[train] * signs[:, None]
            gram = signed @ signed.T
            penalty = np.trace(gram) / (10 * len(train))
            for variant, block in enumerate(blocks):
                h = block[train] * gram + penalty * np.eye(len(train))
                dual = _solve(h, target, penalty)
                shift = block @ (signed * dual[:, None])
                correction = (shift * g).sum(axis=1)
                # Check optimality against the training margins before clipping.
                shortfall = np.maximum(2 - signs * (base[train] + correction[train]), 0)
                residual = float(abs(shortfall - penalty * dual).max())
                if residual > 1e-9 * max(1.0, abs(target).max()):
                    raise ArithmeticError("Squared hinge stationarity failed")
                worst = max(worst, residual)
                idx = (path, variant, held)
                if path == 2:
                    distance = np.linalg.norm(shift[held], axis=1)
                    budget = 0.05 * norm[held]
                    outputs["norm"][idx] = distance
                    outputs["scale"][idx] = np.minimum(
                        1.0, budget / np.maximum(distance, 1e-12)
                    )
                outputs["scores"][idx] = (
                    base[held] + outputs["scale"][idx] * correction[held]
                )

    errors = {}
    for name, reference in outputs.items():
        np.testing.assert_allclose(
            arrays[name], reference, atol=2e-8, rtol=2e-7, equal_nan=False
        )
        errors[name] = float(np.max(np.abs(arrays[name] - reference)))
    return {
        "reproduced": True,
        "maxError": errors["scores"],
        "maxNormError": errors["norm"],
        "maxScaleError": errors["scale"],
        "maxStationarity": worst,
    }
