"""R8396. Confirm two-receipt decisions on new matched delivery histories."""

import numpy as np
import rtm_repair_memodayhold_data as data
import rtm_repair_memomatrix_data as sql

STAGES = ("guardedTwo", "plainTwo", "one")
ARMS = ("internal", "external", "direct", "oracle", "oldCopy")
CONTRASTS = (
    "oneOverall",
    "oneStableRevokeExceptions",
    "oneStableRetainExceptions",
    "plainOverall",
    "bestDirectAcrossBoth",
)


def _validate(policy, n):
    for name, shape in (
        ("first", (n,)),
        ("second", (n, 4)),
        ("choices", (2, n, 21, 4, 5)),
        ("guarded", (2, n, 16, 4, 5)),
    ):
        x = policy[name]
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x > 3).any()
        ):
            raise ValueError(f"Invalid {name} table")
    if n == 0 or (policy["first"][:, None] == policy["second"]).any():
        raise ValueError("Expected two distinct query SKUs")
    mass = policy["mass"]
    if mass.shape != (n, 4, 4) or not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError("Invalid joint receipt probabilities")
    np.testing.assert_allclose(mass.sum(axis=(1, 2)), 1, atol=1e-12, rtol=0)


def _compare(hits, exception):
    """Count all paired contrasts on common draws without storing all draws."""
    n = len(exception)
    # Each row contains the five full-panel counts plus internal correct
    # exceptional targets on the two futures with a stable supplier.
    overall = hits.sum(axis=(3, 4))
    stable = hits[:, :, :, :2, :, 0] & exception[None, None, :, None, :]
    per_history = np.concatenate((overall, stable.sum(axis=4)), axis=-1)
    rows = np.moveaxis(per_history, 2, 0).reshape(n, -1)
    rows = np.column_stack((rows, exception.sum(axis=1))).astype(float)
    totals = np.empty((4097, rows.shape[1]))
    totals[0] = rows.sum(axis=0)
    rng = np.random.default_rng(839604)
    for start in range(1, 4097, 64):
        draw = rng.integers(n, size=(64, n))
        draw += np.arange(64)[:, None] * n
        weights = np.bincount(draw.ravel(), minlength=64 * n).reshape(64, n)
        totals[start : start + 64] = weights @ rows

    support = totals[:, -1]
    if support[0] == 0 or not support[1:].any():
        raise ValueError("No exceptional SKUs for the paired contrast")
    counts = totals[:, :-1].reshape(4097, 2, 3, 7)
    both = counts[:, :, :2, 0]
    direct = counts[:, :, :2, 1:5].max(axis=(2, 3))
    differences = np.empty((4097, 2, 2, 5))
    differences[..., 0] = (both - counts[:, :, 2:3, 0]) / (16 * n)
    differences[..., 3] = (both - counts[:, :, 1:2, 0]) / (16 * n)
    differences[..., 4] = (both - direct[..., None]) / (16 * n)
    exceptional = counts[:, :, :2, 5:] - counts[:, :, 2:3, 5:]
    # Only conditional contrasts are undefined on resamples without exceptions.
    denominator = np.where(support > 0, support, np.nan)
    differences[..., 1:3] = exceptional / denominator[:, None, None, None]
    limits = np.nanquantile(differences[1:], [0.025, 0.975], axis=0)
    return differences[0], np.moveaxis(limits, 0, -1)


def evaluate(raw, policy):
    """Follow both questions for every fork and grade the four target items."""
    n = len(raw["h"])
    _validate(policy, n)
    y = raw["y"]
    if (
        y.shape != (n, 4, 8)
        or y.dtype.kind not in "iu"
        or (y < 0).any()
        or (y > 3).any()
    ):
        raise ValueError("Expected four matched eight-item outcomes")
    rows = np.arange(n)[:, None]
    forks = np.arange(4)
    r = y[rows, forks, policy["first"][:, None]]
    s = y[rows, forks, policy["second"][rows, r]]
    if (policy["mass"][rows, r, s] <= 0).any():
        raise AssertionError("Observed a receipt pair with zero public probability")
    leaves = 4 * r + s
    decisions = np.stack(
        (
            policy["guarded"][:, rows, leaves],
            policy["choices"][:, rows, 5 + leaves],
            policy["choices"][:, rows, 1 + r],
        ),
        axis=1,
    )
    exception = raw["h"][:, 4:] != raw["a"][np.arange(n), raw["b"], 4:]
    hits = decisions == y[None, None, :, :, 4:, None]
    success = hits.mean(axis=4)
    by_exception = np.zeros((2, 3, 4, 2, 5))
    for i, mask in enumerate((~exception, exception)):
        if mask.any():
            by_exception[:, :, :, i] = hits.swapaxes(2, 3)[:, :, :, mask].mean(axis=3)
    delta, interval = _compare(hits, exception)
    return {
        **{name: raw[name] for name in ("y", "b", "d", "retain")},
        "receipt": np.stack((r, s), axis=-1),
        "exception": exception,
        "decisions": decisions,
        "byGroup": success,
        "byFork": success.mean(axis=2),
        "accuracy": success.mean(axis=(2, 3)),
        "byException": by_exception,
        "delta": delta,
        "interval": interval,
    }


def report():
    public = data.read(8392)
    policy = data.read(8395)
    _validate(policy, 4096)
    for key in ("first", "second"):
        np.testing.assert_array_equal(public[key], policy[key])
    # Only create private current accounts after both public and policy pins.
    raw = sql.simulate(839202, 4096, True)
    for key in ("a", "h"):
        np.testing.assert_array_equal(raw[key], public[key])
    return {
        "run": 8396,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8392, 8395)],
        "models": data.MODELS,
        "stages": STAGES,
        "arms": ARMS,
        "forks": ("stableRevoke", "stableRetain", "switchRevoke", "switchRetain"),
        "contrasts": CONTRASTS,
        "seeds": [839202, 839604],
        "layout": (
            "Decisions by model, stage, history, fork, target and reader. "
            "Exception splits are ordinary then exceptional targets. "
            "Each two-receipt internal variant uses the same paired draws. "
            "The direct maximum spans both variants and all four other readers."
        ),
    }, evaluate(raw, policy)


if __name__ == "__main__":
    data.io.save(data.file(8396, "score"), *report())
