"""R7767. Verify independent gain bounds by solving one side analytically."""

from itertools import product

import numpy as np

_EPS = 1e-12
_PAD = 1e-13


def _interval(coeff, right):
    """Minimum and maximum of coeff @ right over a coordinate-wise box."""
    first, last = (coeff * end for end in right)
    return np.stack(
        (np.minimum(first, last).sum(-1), np.maximum(first, last).sum(-1)), -1
    )


def _limits(evidence, kernel, reverse):
    """Visit eight left vertices. Optimize each right coordinate separately."""
    left, right = evidence[..., 0, :], evidence[..., 1, :]
    direction = (1 - 2 * reverse)[..., None]
    raw_box = (0.5 * right, 1.5 * right)
    smooth_box = tuple(0.5 * np.tanh(16 * end) for end in raw_box)
    shape = (*left.shape[:-1], 2, 2)
    bounds = np.broadcast_to([np.inf, -np.inf], shape).copy()
    for gains in product((0.5, 1.5), repeat=3):
        a = left * gains
        scalar = a.sum(-1, keepdims=True) * direction
        weights = ((0.5 * np.tanh(16 * a)) @ kernel) * direction
        interval = np.stack(
            (_interval(scalar, raw_box), _interval(weights, smooth_box)), axis=-2
        )
        bounds[..., 0] = np.minimum(bounds[..., 0], interval[..., 0])
        bounds[..., 1] = np.maximum(bounds[..., 1], interval[..., 1])

    # For shared gains the coordinates are coupled between the tools. Score
    # the actual grid directly, keeping just one candidate at a time.
    grid = np.broadcast_to([np.inf, -np.inf], shape).copy()
    for gains in product((0.5, 1.0, 1.5), repeat=3):
        a, b = left * gains, right * gains
        plain = a.sum(-1) * b.sum(-1)
        smooth = ((np.tanh(16 * a) @ kernel) * np.tanh(16 * b)).sum(-1) / 4
        values = np.stack((plain, smooth), -1) * direction
        grid[..., 0] = np.minimum(grid[..., 0], values)
        grid[..., 1] = np.maximum(grid[..., 1], values)
    return bounds + [-_PAD, _PAD], grid


def _table(x, shape):
    value = np.asarray(x)
    if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
        raise ValueError("Invalid gain diagnostic dimensions, type or values")
    return value.astype(np.float64, copy=False)


def _credit(intervals, truth):
    # The ternary decision is monotonic, so maximum credit is attained at
    # either endpoint even if the shared gain grid has gaps.
    choice = (intervals > _EPS).astype(np.int8) - (intervals < -_EPS).astype(np.int8)
    fixed = (choice[..., 0] == choice[..., 1]).mean((0, 1))
    points = 1 + truth[..., None, None] * choice
    best = points.max(-1).mean((0, 1)) / 2
    return fixed, best


def verify(raw, ref, z, y):
    if len(raw) != 2:
        raise ValueError("Expected two model records")
    kernels = _table(ref["kernel"], (2, 2, 3, 3))[:, 0]
    _, _, lf, rf, reverse = np.array(list(np.ndindex(64, 2, 2, 2, 2))).T
    targets = np.array(
        [np.where((lf ^ a) == (rf ^ b ^ reverse), 1, -1) for a, b in np.ndindex(2, 2)],
        dtype=np.int8,
    )
    shape = (2, 4, 1024, 2, 2)
    bounds = _table(z["bounds"], shape)
    grid = _table(z["grid"], shape)
    totals = {k: np.empty((2, 2)) for k in ("fixed", "upper", "oracle")}
    for m, record in enumerate(raw):
        source = np.asarray(record["contextSignal"])
        if source.ndim != 5 or not source.shape[1]:
            raise ValueError("Missing fixed-gain evidence")
        base = _table(source[:, 0], (4, 1024, 2, 3))
        relaxed, shared = _limits(base, kernels[m], reverse)
        for k, archived, check in (
            ("bounds", bounds[m], relaxed),
            ("grid", grid[m], shared),
        ):
            if np.any(archived[..., 0] > archived[..., 1]):
                raise ValueError("Reversed margin endpoints")
            np.testing.assert_allclose(
                archived, check, rtol=2e-14, atol=2e-14, err_msg=k
            )
        # Keep the saved precision for votes at the tolerance boundary.
        totals["fixed"][m], totals["upper"][m] = _credit(bounds[m], targets)
        _, totals["oracle"][m] = _credit(grid[m], targets)
    for key, value in totals.items():
        observed = _table(y[key], (2, 2))
        np.testing.assert_array_equal(observed, value, err_msg=key)
    return totals


def report(*, save=False):
    import rtm_repair_memogainrange_policy as p
    import rtm_repair_memoresidual_data as src

    pins = p.PINS
    raw = []
    for n, name in enumerate(src.MODELS, 7754):
        data = p.io.load(src.file(n, name), pins[n])
        raw.append({"contextSignal": data["contextSignal"][:, :1].copy()})
        del data
    ref = {"kernel": p.io.load(src.file(7756, "policy"), pins[7756])["kernel"]}
    z = p.io.load(p.file(7765, "policy"), pins[7765])
    y = p.io.load(p.file(7766, "score"), pins[7766])
    metadata = {
        "run": 7767,
        "registration": p.REG,
        "sources": [pins[n] for n in (7754, 7755, 7756, 7765, 7766)],
        "layout": "Optimize the right side analytically on each left vertex. Verify shared scales, ternary invariance and truth-aware limits for both external readers.",
    }
    result = verify(raw, ref, z, y)
    if save:
        p.io.save(p.file(7767, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
