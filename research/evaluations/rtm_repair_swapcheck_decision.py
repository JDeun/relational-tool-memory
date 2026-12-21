"""R6747. Paired history-swap effects conditional on fixed bodies and pairs."""

import numpy as np
import rtm_repair_swapcheck_score as src

SEED = 674502
REPS = 10000
GATES = ("history", "order", "on", "off")
HEADS = ("off", "internal", "linear", "tanh", "tangent", "tangentFit", "empty")
DEST = src.file(6747, "decision")


def units(pair, metric):
    """Collapse paired directions and the two primary conditions before resampling."""
    pair, metric = np.asarray(pair), np.asarray(metric)
    if (
        pair.shape != (2, 4, 2)
        or pair.dtype.kind not in "iu"
        or not np.array_equal(np.sort(pair.ravel()), np.arange(16))
        or not (pair % 2 == np.arange(2)[:, None, None]).all()
        or metric.shape != (2, 2, 4, 7, 4, 2, 16, 4)
        or metric.dtype.kind != "f"
        or not np.isfinite(metric).all()
    ):
        raise ValueError("Invalid path pairing or metric layout")
    m = metric.astype(float, copy=False)
    rates = m[..., [0, 1, 3]]
    if (rates < 0).any() or (rates > 1).any():
        raise ValueError("Expected probabilities")
    np.testing.assert_allclose(m[..., 0] - m[..., 1], m[..., 2], rtol=0, atol=1e-12)
    # Both readers without history, and every disabled reader, are path-invariant.
    for null in (m[:, :, :, 0], m[:, :, :, 6], m[:, :, 3]):
        if np.any(null[..., 2:] != 0):
            raise ValueError("Nonzero effect without history")
    grouped = np.take(m[:, :, :, :, :2], pair, axis=-2)
    return grouped.mean((4, 8))


def bootstrap(grouped, draws=REPS):
    """Common multiplicities for every model, seed, gate, reader and metric."""
    if grouped.shape != (2, 2, 4, 7, 2, 2, 4, 4) or draws < 1:
        raise ValueError("Invalid grouped observations or replicate count")
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(4, np.full(4, 0.25), size=(draws, 2, 2))
    return (
        np.einsum("bgpk,...gpki->b...i", counts, grouped[..., 2:], optimize=True) / 16
    )


def decide(pair, metric):
    grouped = units(pair, metric)
    mean = grouped.mean((4, 5, 6))
    draws = bootstrap(grouped)
    interval = np.quantile(draws, [0.025, 0.975], axis=0)
    # Metric 2 is recovery gain. The bootstrap keeps metrics 2 and 3 only.
    passed = np.stack(
        (
            mean[..., 2] >= 0.001 - 1e-12,
            interval[0, ..., 0] > 0,
            mean[..., 3] <= 0.01 + 1e-12,
        ),
        axis=-1,
    )
    checks = passed[:, :, 0, 1]
    model = checks.all((1, 2))
    primary = mean[:, :, 0, 1, 2:]
    gap = primary[..., 0] - mean[:, :, 0, 4, 2]
    gap_draws = draws[:, :, :, 0, 1, 0] - draws[:, :, :, 0, 4, 0]
    return {
        "mean": mean,
        "interval": interval,
        "pass": passed,
        "check": checks,
        "modelPass": model,
        "screen": np.asarray(model.all()),
        "gap": gap,
        "gapInterval": np.quantile(gap_draws, [0.025, 0.975], axis=0),
        "predictions": np.array(
            [
                (primary[..., 0].mean(1) > 0).all(),
                (primary[..., 1].mean(1) > 0.01 + 1e-12).all(),
                abs(gap.mean()) < 0.01 - 1e-12,
            ]
        ),
    }


def report():
    src.io.load(src.file(6746, "verify"), src.PINS[6746])
    scored = src.io.load(src.DEST, src.PINS[6745])
    result = decide(scored["pair"], scored["metric"])
    return {
        "run": 6747,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in (6745, 6746)],
        "seed": SEED,
        "replicates": REPS,
        "gates": GATES,
        "heads": HEADS,
        "layout": (
            "Mean by model, seed, gate and head for own reward, swapped reward, "
            "difference and literal answer change. Equal weights over strong and "
            "irregular, both populations and both parities. Interval prepends "
            "2.5 and 97.5 percentiles and retains the last two metrics only. "
            "Each draw resamples four whole path pairs per population and parity. "
            "Pass tests gain, positive lower bound and literal protection. Check "
            "selects history and internal by model and seed. Gap compares their "
            "gain with the same-matrix tangent gain. Predictions test positive "
            "gain and more than one percent literal changes for both seed-averaged "
            "models, then an absolute grand mean gap below one percentage point. "
            "Conditional mechanism diagnostic on reused prompts and fixed pairs."
        ),
    }, result


if __name__ == "__main__":
    src.io.save(DEST, *report())
