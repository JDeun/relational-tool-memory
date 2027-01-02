"""R8381. Join frozen delivery forecasts to four SQL futures per history."""

import numpy as np
import rtm_repair_memomatrix_data as data

STAGES = ("adaptivePost", "fixedFirstPost", "pre")
ARMS = (
    "internal",
    "external",
    "direct",
    "off",
    "noEpisode",
    "noRelation",
    "fixed",
    "oldCopy",
    "columnMode",
    "trainBayes",
    "testBayes",
)
COMPARISONS = ("off", "noEpisode", "noRelation", "fixed", "preInternal", "bestDirect")


def _compare(group_accuracy):
    """Keep all four futures and six targets together, sharing draws across models."""
    n = group_accuracy.shape[2]
    # Work in counts until the final division so that exact ties stay ties.
    hits = np.rint(group_accuracy * 6).astype(np.int64).sum(axis=3)
    after = hits[:, 0]
    columns = np.concatenate(
        (
            after[:, :, [0, 3, 4, 5, 6]],
            hits[:, 2, :, :1],
            after[:, :, [1, 2, 7, 8, 9]],
        ),
        axis=2,
    )
    rng = np.random.default_rng(837704)
    totals = np.empty((2, 4097, columns.shape[-1]), dtype=np.int64)
    totals[:, 0] = columns.sum(axis=1)
    for start in range(1, 4097, 128):
        draws = rng.integers(n, size=(128, n))
        totals[:, start : start + 128] = columns[:, draws].sum(axis=2)
    rivals = np.concatenate(
        (totals[:, :, 1:6], totals[:, :, 6:].max(axis=2, keepdims=True)), axis=2
    )
    differences = (totals[:, :, :1] - rivals) / (24 * n)
    delta = differences[:, 0]
    interval = np.quantile(differences[:, 1:], [0.025, 0.975], axis=1).transpose(
        1, 2, 0
    )
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    return {
        "delta": delta,
        "interval": interval,
        "improved": passed[:, :5].all(axis=1),
        "internal": passed.all(axis=1),
    }


def _validate(policy, n):
    probe, p, mass = (np.asarray(policy[key]) for key in ("probe", "p", "mass"))
    if (
        n < 1
        or probe.shape != (n,)
        or probe.dtype.kind not in "iu"
        or not np.isin(probe, (0, 1)).all()
    ):
        raise ValueError("Expected one of the first two SKUs per history")
    for values, shape in ((p, (2, n, 2, 5, 6, 11, 4)), (mass, (n, 2, 4))):
        if (
            values.shape != shape
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
            or (values < 0).any()
            or not np.allclose(values.sum(axis=-1), 1, rtol=0, atol=1e-5)
        ):
            raise ValueError("Invalid probability table")
    return probe, p, mass


def evaluate(raw, policy):
    """Score one frozen policy on matched worlds, with pre and fixed references."""
    y, h = raw["y"], raw["h"]
    n = len(h)
    probe, p, mass = _validate(policy, n)
    if (
        y.shape != (n, 4, 8)
        or y.dtype.kind not in "iu"
        or not np.isin(y, np.arange(4)).all()
    ):
        raise ValueError("Expected four eight-SKU futures per history")
    rows = np.arange(n)
    target = y[:, :, 2:]
    previous = h[:, 2:]
    exception = previous != raw["a"][rows, raw["b"], 2:]
    exception_count = np.bincount(exception.ravel().astype(int), minlength=2)
    decisions = np.empty((2, 3, n, 4, 6, 11), np.uint8)
    brier = np.empty((2, 3, n, 4, 11), dtype=np.float64)
    ceiling = np.empty((2, 3), dtype=np.float64)
    target_hot = np.eye(4)[target][..., None, :]
    first = np.zeros(n, dtype=np.int64)
    for j in range(2):
        for stage, query in enumerate((probe, first, first)):
            # Branch zero is the prediction made before a current response.
            if stage == 2:
                forecast = p[j, rows, query, 0][:, None]
                ceiling[j, stage] = forecast[..., 10, :].max(axis=-1).mean(dtype=float)
            else:
                answer = y[rows, :, query]
                forecast = p[j, rows[:, None], query[:, None], 1 + answer]
                # Integrate the maximum posterior over *possible* receipts,
                # independently of the four realized test futures.
                posterior = p[j, rows, query, 1:, :, 10, :]
                best = posterior.max(axis=-1).mean(axis=-1, dtype=float)
                ceiling[j, stage] = (best * mass[rows, query]).sum(axis=1).mean()
            decisions[j, stage] = forecast.argmax(axis=-1)
            errors = forecast - target_hot
            brier[j, stage] = np.square(errors).sum(axis=-1).mean(axis=2)

    # Preserve the exact bound computed before policy probabilities were rounded.
    if "ceiling" in policy:
        source = np.asarray(policy["ceiling"])
        if source.shape != (2, 2) or not np.isfinite(source).all():
            raise ValueError(
                "Expected fixed and adaptive bounds before and after probing"
            )
        exact = np.broadcast_to(source[[1, 0, 0], [1, 1, 0]], ceiling.shape)
        np.testing.assert_allclose(ceiling, exact, atol=2e-7, rtol=0)
        np.testing.assert_allclose(source[0, 0], source[1, 0], atol=1e-12, rtol=0)
        ceiling = exact.copy()

    hits = decisions == target[None, None, ..., None]
    copied = decisions == previous[None, None, :, None, :, None]
    accuracy = hits.mean(axis=4)

    def split(values):
        result = np.zeros((2, 3, 4, 2, 11), dtype=float)
        for flag, count in enumerate(exception_count):
            if count:
                mask = (exception == flag)[None, None, :, None, :, None]
                result[:, :, :, flag] = (values & mask).sum(axis=(2, 4)) / count
        return result

    return {
        **{key: raw[key] for key in ("y", "b", "d", "retain")},
        "probe": probe,
        "exception": exception,
        "exceptionCount": exception_count,
        "decision": decisions,
        "accuracy": accuracy.mean(axis=(2, 3)),
        "brier": brier.mean(axis=(2, 3)),
        "byGroup": accuracy,
        "byGroupBrier": brier,
        "byFork": accuracy.mean(axis=2),
        "byForkBrier": brier.mean(axis=2),
        "copy": split(copied),
        "byException": split(hits),
        "ceiling": ceiling,
        **_compare(accuracy),
    }


def report():
    public = data.read(8377)
    policy = data.read(8380)
    _validate(policy, 1024)
    # No evaluation query is issued before both pinned inputs are loaded.
    raw = data.simulate(837702, 1024, True)
    for key in ("a", "h"):
        np.testing.assert_array_equal(raw[key], public[key])
    return {
        "run": 8381,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8377, 8380)],
        "models": data.MODELS,
        "arms": ARMS,
        "stages": STAGES,
        "forks": ("stableRevoke", "stableRetain", "switchRevoke", "switchRetain"),
        "contrasts": COMPARISONS,
        "layout": "Decisions by model, stage, history, fork, target SKU and arm. Days use codes 0 to 3. By-exception accuracy and copy rates split ordinary then exceptional SKUs within each fork. Statistical gates exclude separate model execution checks.",
    }, evaluate(raw, policy)


if __name__ == "__main__":
    data.io.save(data.file(8381, "score"), *report())
