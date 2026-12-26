"""R8990. Audit the exchangeable-history correction and paired calibration gains."""

import numpy as np
import rtm_repair_memodayorderless_data as data

SHAPE = (3, 256, 64)
TOL = 1e-12


def _eligible(obs):
    """Rebuild eligible addresses from the historical offers and probe indices."""
    history, actions = obs["history"], obs["actions"]
    if history.shape != (256, 64, 2, 3) or history.dtype.kind not in "iu":
        raise ValueError("Invalid history panel")
    a, b, receipt = np.moveaxis(history, -1, 0)
    if np.any((a == b) | ((receipt != a) & (receipt != b))):
        raise ValueError("Invalid historical offers or receipts")
    if (
        actions.shape != (3, 256, 8, 3)
        or actions.dtype.kind not in "iu"
        or (actions < 0).any()
        or (actions >= 8).any()
    ):
        raise ValueError("Invalid probe indices")
    queried = np.zeros((3, 256, 8, 8), dtype=bool)
    np.put_along_axis(queried, actions.astype(np.intp), True, axis=-1)
    conflicts = np.count_nonzero(receipt == a, axis=-1) == 1
    return conflicts[None] & ~queried.reshape(SHAPE)


def _interval(per_world):
    draws = np.random.default_rng(898704).integers(256, size=(4096, 256))
    bounds = np.empty((3, 2))
    for regime, gain in enumerate(per_world):
        ordered = np.sort(gain[draws].mean(axis=1))
        for k, tail in enumerate((1, 39)):
            i, r = divmod((len(draws) - 1) * tail, 40)
            bounds[regime, k] = ((40 - r) * ordered[i] + r * ordered[i + 1]) / 40
    return bounds


def check(lock, source, expected):
    p, mask = lock["prob"], lock["mask"]
    if mask.shape != SHAPE or mask.dtype.kind != "b":
        raise ValueError("Invalid eligibility mask")
    if (
        source.shape != SHAPE
        or source.dtype.kind not in "biu"
        or not np.isin(source, (0, 1)).all()
    ):
        raise ValueError("Expected binary source labels")
    if (
        p.shape != (3, 256, 5, 64)
        or p.dtype != np.float64
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Invalid source probabilities")
    if np.any(np.abs(p[:, :, 4][mask] - 0.5) > TOL):
        raise ValueError("Analytic probability is not tied on an eligible policy")
    for arm in (0, 1):
        reference = p[:, :, arm].copy()
        reference[mask] = 0.5
        np.testing.assert_array_equal(
            reference, p[:, :, arm + 2], err_msg="correction mask"
        )

    choice = p > 0.5 + TOL
    truth = source[:, :, None, :]
    wrong = np.count_nonzero(choice != truth, axis=(1, 3))
    error = np.where(truth == 1, 1.0 - p, p)
    losses = np.square(error).mean(axis=-1)
    brier = losses.mean(axis=1)
    swaps = np.stack(
        [
            np.count_nonzero(choice[:, :, k] != choice[:, :, k + 1], axis=(1, 2))
            for k in (0, 2)
        ],
        axis=-1,
    )
    moved = np.stack(
        [
            np.count_nonzero(np.abs(p[:, :, k] - p[:, :, k + 1]) > TOL, axis=(1, 2))
            for k in (0, 2)
        ],
        axis=-1,
    )
    # Recount the improvement independently as a difference of squares per item.
    before, after = p[:, :, 0], p[:, :, 2]
    factored = ((before - after) * (before + after - 2.0 * source)).mean(axis=-1)
    improvement = losses[:, :, 0] - losses[:, :, 2]
    np.testing.assert_allclose(factored, improvement, atol=1e-14, rtol=0)
    gain = improvement.mean(axis=1)
    ci = _interval(improvement)
    passed = (
        (swaps[:, 0] > 0)
        & (10 * swaps[:, 1] <= swaps[:, 0])
        & (gain >= 0.00005)
        & (ci[:, 0] > 0)
    )
    checked = {
        "meanHits": 64 - wrong / 256,
        "brier": brier,
        "eligible": np.count_nonzero(mask, axis=(1, 2)),
        "swaps": swaps,
        "moved": moved,
        "gain": gain,
        "ci": ci,
        "passed": passed,
    }
    if checked.keys() != expected.keys():
        raise ValueError("Missing or unknown R8989 field")
    for key, value in checked.items():
        np.testing.assert_equal(expected[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                expected[key], value, atol=1e-12, rtol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(
                expected[key], value, strict=True, err_msg=key
            )
    return checked


def report():
    obs, lock, score = map(data.read, range(8987, 8990))
    np.testing.assert_array_equal(
        _eligible(obs), lock["mask"], strict=True, err_msg="mask"
    )
    checked = check(lock, data.labels(obs["seeds"]), score)
    return {
        "run": 8990,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8987, 8990)],
        "layout": (
            "Shared, mixed and independent regimes. Eligibility independently "
            "rebuilt from two receipts and local probes. Verified ties, reversals "
            "and paired world Brier improvements across 4096 resamples."
        ),
    }, {"reproduced": np.ones(3, dtype=bool), "passed": checked["passed"]}


if __name__ == "__main__":
    data.io.save(data.file(8990, "verify"), *report())
