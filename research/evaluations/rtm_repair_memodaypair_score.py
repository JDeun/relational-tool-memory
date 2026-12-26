"""R8387. Grade the frozen two-question tree against matched SQL accounts."""

import numpy as np
import rtm_repair_memodaypair_data as data
from rtm_repair_memodaypair_policy import ARMS
from rtm_repair_memomatrix_data import simulate

STAGES = ("both", "one", "prior")
COMPARISONS = ("off", "noEpisode", "noRelation", "fixed", "oneInternal", "bestDirect")


def _validate(policy, n):
    first, second = policy["first"], policy["second"]
    if (
        n == 0
        or first.shape != (n,)
        or second.shape != (n, 4)
        or any(
            v.dtype.kind not in "iu" or (v < 0).any() or (v > 3).any()
            for v in (first, second)
        )
        or (second == first[:, None]).any()
    ):
        raise ValueError("Expected two distinct probe SKUs in every path")
    p, mass, ceiling = policy["p"], policy["mass"], policy["ceiling"]
    if (
        p.shape != (2, n, 21, 4, 10, 4)
        or mass.shape != (n, 4, 4)
        or ceiling.shape != (3,)
        or any(
            v.dtype.kind != "f" or not np.isfinite(v).all() or (v < 0).any()
            for v in (p, mass, ceiling)
        )
    ):
        raise ValueError("Invalid forecast table")
    np.testing.assert_allclose(p.sum(-1, dtype=float), 1, rtol=0, atol=2e-7)
    np.testing.assert_allclose(mass.sum((1, 2)), 1, rtol=0, atol=1e-12)
    return first, second, p


def _compare(hits, exception):
    """Resample histories, pairing all forks, targets, methods and models."""
    n = len(exception)
    rng = np.random.default_rng(838304)
    weights = np.ones((4097, n))
    for start in range(1, 4097, 128):
        draws = rng.integers(n, size=(128, n))
        encoded = draws + n * np.arange(128)[:, None]
        weights[start : start + 128] = np.bincount(
            encoded.ravel(), minlength=128 * n
        ).reshape(128, n)

    tallies = weights @ hits[:, 0].sum(axis=(2, 3))
    one = weights @ hits[:, 1, ..., 0].sum(axis=(2, 3))[..., None]
    direct = tallies[:, :, [1, 2, 7, 8, 9]].max(axis=-1, keepdims=True)
    controls = np.concatenate((tallies[..., 3:7], one, direct), axis=2)
    contrasts = (tallies[:, :, :1] - controls) / (16 * n)
    delta = contrasts[:, 0]
    interval = np.quantile(contrasts[:, 1:], [0.025, 0.975], axis=1).transpose(1, 2, 0)
    passed = (delta >= 0.02) & (interval[..., 0] > 0)

    # Each eligible exception has equal weight. Recompute the denominator
    # on the very same draws used to compare full-panel accuracy.
    denominator = weights @ exception.sum(axis=1)
    gain = hits[:, 0, :, :2, :, 0].astype(int) - hits[:, 1, :, :2, :, 0]
    numerator = weights @ (gain * exception[None, :, None, :]).sum(axis=3)
    valid = denominator > 0
    if not valid[0] or not valid[1:].any():
        raise ValueError("Exception contrasts require observed exceptional SKUs")
    lift = numerator[:, valid] / denominator[None, valid, None]
    exception_interval = np.quantile(lift[:, 1:], [0.025, 0.975], axis=1)
    return {
        "delta": delta,
        "interval": interval,
        "improved": passed[:, 4],
        "selective": (
            (lift[:, 0, 0] >= 0.10)
            & (exception_interval[0, :, 0] > 0)
            & (exception_interval[0, :, 1] >= -0.02)
        ),
        "internal": passed.all(axis=1),
        "exceptionDelta": lift[:, 0],
        "exceptionInterval": exception_interval.transpose(1, 2, 0),
    }


def evaluate(raw, policy):
    """Select a conditional second probe, then grade the four held-out SKUs."""
    y, h = raw["y"], raw["h"]
    n = len(h)
    first, second, p = _validate(policy, n)
    if (
        y.shape != (n, 4, 8)
        or y.dtype.kind not in "iu"
        or (y < 0).any()
        or (y > 3).any()
    ):
        raise ValueError("Expected four matched eight-SKU futures")
    rows = np.arange(n)[:, None]
    forks = np.arange(4)
    r = y[rows, forks, first[:, None]]
    s = y[rows, forks, second[rows, r]]
    if (policy["mass"][rows, r, s] <= 0).any():
        raise AssertionError("SQL returned a receipt pair outside the public model")
    target = y[:, :, 4:]
    previous = h[:, 4:]
    exception = previous != raw["a"][np.arange(n), raw["b"], 4:]
    counts = np.bincount(exception.ravel().astype(int), minlength=2)
    decision = np.empty((2, 3, n, 4, 4, 10), dtype=np.uint8)
    squared = np.empty((2, 3, n, 4, 10), dtype=float)
    target_hot = np.eye(4)[target][..., None, :]
    for stage, branch in enumerate((5 + 4 * r + s, 1 + r, np.zeros_like(r))):
        for model in range(2):
            f = p[model, rows, branch]
            decision[model, stage] = f.argmax(axis=-1)
            squared[model, stage] = np.square(f - target_hot).sum(axis=-1).mean(axis=2)
    hits = decision == target[None, None, ..., None]
    copied = decision == previous[None, None, :, None, :, None]
    accuracy = hits.mean(axis=4)

    def split(values):
        result = np.zeros((2, 3, 4, 2, 10), dtype=float)
        for flag, count in enumerate(counts):
            if count:
                mask = (exception == flag)[None, None, :, None, :, None]
                result[:, :, :, flag] = (values & mask).sum(axis=(2, 4)) / count
        return result

    return {
        **{key: raw[key] for key in ("b", "d", "retain", "y")},
        "first": first,
        "second": second,
        "receipt": np.stack((r, s), axis=-1),
        "exception": exception,
        "exceptionCount": counts,
        "decision": decision,
        "accuracy": accuracy.mean(axis=(2, 3)),
        "brier": squared.mean(axis=(2, 3)),
        "byGroup": accuracy,
        "byGroupBrier": squared,
        "byFork": accuracy.mean(axis=2),
        "byForkBrier": squared.mean(axis=2),
        "byException": split(hits),
        "copy": split(copied),
        "ceiling": np.tile(policy["ceiling"], (2, 1)),
        **_compare(hits, exception),
    }


def report():
    public = data.read(8383)
    policy = data.read(8386)
    _validate(policy, 1024)
    for key in ("first", "second"):
        np.testing.assert_array_equal(public[key], policy[key])
    # Current SQL accounts are created only after both artifacts are pinned.
    raw = simulate(838302, 1024, True)
    for key in ("a", "h"):
        np.testing.assert_array_equal(raw[key], public[key])
    return {
        "run": 8387,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8383, 8386)],
        "models": data.MODELS,
        "stages": STAGES,
        "arms": ARMS,
        "contrasts": COMPARISONS,
        "forks": ("stableRevoke", "stableRetain", "switchRevoke", "switchRetain"),
        "layout": (
            "Decisions by model, stage, history, fork, target SKU and arm. "
            "Copy and byException split ordinary then exceptional targets. "
            "Exception contrasts measure both minus one internal accuracy "
            "on stableRevoke and stableRetain exceptions respectively. "
            "Improved tests the added receipt, selective tests exception recovery, "
            "and internal tests all six contrasts. Execution checks are separate."
        ),
    }, evaluate(raw, policy)


if __name__ == "__main__":
    data.io.save(data.file(8387, "score"), *report())
