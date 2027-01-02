"""R9036. Audit frozen decisions, paired question intervals and exact restoration."""

import numpy as np


def _intervals(correct):
    """Recount internal-minus-control hits using paired resampling weights."""
    draws = np.random.default_rng(903505).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(row, minlength=32) for row in draws])
    groups = np.empty((3, 6, 32), dtype=np.int64)
    for i in range(32):
        # Two consecutive translations and all four reports stay together.
        pair = correct[:, :, 2 * i : 2 * (i + 1)]
        groups[:, :, i] = np.count_nonzero(pair, axis=(2, 3))
    sampled = groups @ weights.T
    ordered = np.sort(sampled[:, 1:2] - sampled, axis=-1)
    result = np.empty((3, 6, 2))
    for end, tail in enumerate((1, 39)):
        # Interpolate at 1/40 and 39/40 without using the scorer's quantile.
        rank, rem = divmod((len(draws) - 1) * tail, 40)
        result[..., end] = (
            (40 - rem) * ordered[..., rank] + rem * ordered[..., rank + 1]
        ) / 40
    return result


def check(lock, target, expected):
    pred = lock["pred"]
    if (
        pred.shape != (3, 6, 64, 4)
        or pred.dtype != np.int64
        or not np.isin(pred, (0, 1)).all()
    ):
        raise ValueError("Expected binary int64 decisions in three bank states")
    if (
        target.shape != (64, 4)
        or target.dtype.kind not in "biu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Expected four binary labels per policy")
    if not np.array_equal(pred[0], pred[2]):
        raise ValueError("Restoration changed a clean decision")

    correct = pred == target
    hits = np.count_nonzero(correct, axis=(2, 3))
    delta = hits[:, 1:2] - hits
    ci = _intervals(correct)
    flips = np.count_nonzero(pred != pred[0], axis=(2, 3))

    def beats(state, arm):
        return delta[state, arm] >= 4 and ci[state, arm, 0] > 0

    unique = all(beats(s, k) for s in (0, 1) for k in (0, 2, 3))
    robust = beats(1, 4) and hits[1, 1] >= hits[0, 1] - 4
    checked = {
        "hits": hits,
        "delta": delta,
        "ci": ci,
        "flips": flips,
        "unique": np.asarray(unique),
        "robust": np.asarray(robust),
    }
    if checked.keys() != expected.keys():
        raise ValueError("Missing or unexpected R9035 field")
    # With 4096 integer-valued samples both quantile ranks have exact
    # eighth-integer fractions, so all six fields can be compared exactly.
    for key, value in checked.items():
        np.testing.assert_array_equal(expected[key], value, strict=True, err_msg=key)
    return checked


def report():
    import rtm_repair_memodaycenterbank_data as data

    checked = check(data.read(9034), data.labels(), data.read(9035))
    return {
        "run": 9036,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9031, 9034, 9035)],
        "layout": (
            "Exact clean/restored decision equality for all six arms. "
            "Resampled 32 paired bilingual questions with all four reports "
            "and recomputed both gates from frozen decisions."
        ),
    }, {
        "reproduced": np.asarray(True),
        "unique": checked["unique"],
        "robust": checked["robust"],
    }


if __name__ == "__main__":
    import rtm_repair_memodaycenterbank_data as data

    data.io.save(data.file(9036, "verify"), *report())
