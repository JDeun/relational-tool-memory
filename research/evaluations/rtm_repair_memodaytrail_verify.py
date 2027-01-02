"""R9023. Independently recount 36-day source accuracy and calibration."""

import numpy as np
import rtm_repair_memodaytrail_data as data

SHAPE = (128, 36, 64)


def _paired(daily):
    """Resample whole trajectories, excluding the 32 constant-rate controls."""
    improvement = (daily[:96] - daily[:96, :, :1]).sum(axis=1) / 36
    draws = np.random.default_rng(901908).integers(96, size=(4096, 96))
    ci = np.empty((5, 2))
    for k in range(5):
        ordered = np.sort(improvement[:, k][draws].mean(axis=-1))
        for end, tail in enumerate((1, 39)):
            i, r = divmod((len(ordered) - 1) * tail, 40)
            ci[k, end] = ((40 - r) * ordered[i] + r * ordered[i + 1]) / 40
    return improvement.mean(axis=0), ci


def check(lock, source, expected):
    prob, asked = lock["prob"], lock["asked"]
    if (
        prob.shape != (128, 36, 5, 64)
        or prob.dtype != np.float64
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (prob > 1).any()
    ):
        raise ValueError("Invalid source probability panel")
    if (
        source.shape != SHAPE
        or source.dtype.kind not in "iu"
        or not np.isin(source, (0, 1)).all()
    ):
        raise ValueError("Invalid source labels")
    if (
        asked.shape != SHAPE
        or asked.dtype.kind != "b"
        or np.any(asked.sum(axis=-1) != 24)
    ):
        raise ValueError("Expected 24 queried addresses per day and stream")

    daily = np.empty((128, 36, 5))
    hits = np.empty((4, 5))
    brier = np.empty_like(hits)
    phases = np.empty((4, 3, 5))
    first = np.empty_like(phases)
    last = np.empty_like(phases)
    confidence = np.empty_like(phases)
    for regime in range(4):
        streams = slice(32 * regime, 32 * (regime + 1))
        truth = source[streams]
        for k in range(5):
            p = prob[streams, :, k]
            wrong = np.count_nonzero((p > 0.5 + 1e-12) != truth)
            hits[regime, k] = 64 - wrong / (32 * 36)
            error = np.where(truth == 1, 1.0 - p, p)
            daily[streams, :, k] = np.square(error).sum(axis=2) / 64
            brier[regime, k] = daily[streams, :, k].mean()
            for phase in range(3):
                start = 12 * phase
                period = daily[streams, start : start + 12, k]
                phases[regime, phase, k] = period.mean()
                first[regime, phase, k] = period[:, :3].mean()
                last[regime, phase, k] = period[:, -3:].mean()
                end = slice(start + 9, start + 12)
                untouched = p[:, end][~asked[streams, end]]
                confidence[regime, phase, k] = np.abs(untouched - 0.5).mean()

    gain, ci = _paired(daily)
    wins = (gain >= 0.0005) & (ci[:, 0] > 0)
    passed = wins[1] and wins[2]
    before, dip, after = confidence[0, :, 0]
    checked = {
        "brier": brier,
        "hits": hits,
        "phases": phases,
        "first": first,
        "last": last,
        "confidence": confidence,
        "gain": gain,
        "ci": ci,
        "passed": np.asarray(passed),
        "strong": np.asarray(passed and wins[3] and wins[4]),
        "recovery": np.asarray(dip < before and dip < after),
    }
    if expected.keys() != checked.keys():
        raise ValueError("Missing or unknown R9022 field")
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
    obs, lock, score = map(data.read, (9019, 9021, 9022))
    checked = check(lock, data.labels(obs["seeds"]), score)
    return {
        "run": 9023,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9019, 9021, 9022)],
        "layout": (
            "Four schedules, 32 streams each. Replayed all five probabilities "
            "against labels, with confidence measured only on unqueried addresses "
            "on the last three days of each phase. Paired intervals use only "
            "the 96 changing streams."
        ),
    }, {
        "reproduced": np.ones(4, dtype=bool),
        **{k: checked[k] for k in ("passed", "strong", "recovery")},
    }


if __name__ == "__main__":
    data.io.save(data.file(9023, "verify"), *report())
