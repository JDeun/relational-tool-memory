"""R9140. Reconcile timed queries with R9135 and independently audit cost ratios."""

import numpy as np
import rtm_repair_memodayninth_data as prev
import rtm_repair_memodayreadcost_measure as data

_SHAPE = (16, 4, 64, 3)


def _validate(ref, raw):
    eq = np.testing.assert_array_equal
    for key, shape in (
        ("wall", _SHAPE),
        ("cpu", _SHAPE),
        ("sequence", _SHAPE),
        ("decision", (*_SHAPE, 32)),
        ("sites", (*_SHAPE, 9)),
        ("bits", (*_SHAPE, 9)),
        ("counts", _SHAPE),
        ("storage", (3,)),
        ("build", (3,)),
    ):
        values = raw[key]
        kinds = "biu" if key == "decision" else "iu"
        if values.shape != shape or values.dtype.kind not in kinds:
            raise ValueError(f"Invalid {key} measurements")
    for clock in ("wall", "cpu"):
        if raw[clock].dtype != np.int64 or np.any(raw[clock] <= 0):
            raise ValueError(f"Expected positive int64 {clock} nanoseconds")
    if np.any(raw["build"] <= 0):
        raise ValueError("Missing build times")
    eq(raw["storage"], 155 + np.array([1024, 2304, 2304]))
    sequence = raw["sequence"]
    if np.any(np.sort(sequence, axis=-1) != np.arange(3)):
        raise ValueError("Every map must execute three different paths")
    _, frequency = np.unique(sequence[:, :3].reshape(-1, 3), axis=0, return_counts=True)
    if len(frequency) != 6 or np.any(frequency != 512):
        raise ValueError("Unbalanced execution orders in the primary regimes")

    sites, bits = raw["sites"], raw["bits"]
    for arm, old in enumerate((0, 1, 4)):
        eq(raw["decision"][..., arm, :], ref["decision"][..., old, :])
        eq(raw["counts"][..., arm], ref["calls"][..., old])
        for field, index in ((sites, 0), (bits, 1)):
            eq(field[..., arm, :8], ref["log"][..., index])
            ninth = ref["extra"][..., old - 1, index] if old else -1
            eq(field[..., arm, 8], ninth)
    if not np.isin(raw["decision"], (0, 1)).all():
        raise ValueError("Expected binary decisions")
    if not np.isin(raw["counts"], (8, 9)).all():
        raise ValueError("Expected eight or nine site observations")
    active = np.arange(9) < raw["counts"][..., None]
    if (
        np.any(sites[~active] != -1)
        or np.any(bits[~active] != -1)
        or np.any((sites[active] < 0) | (sites[active] >= 32))
        or np.any(np.diff(np.sort(sites, axis=-1), axis=-1) == 0)
        or not np.isin(bits[active], (0, 1)).all()
    ):
        raise ValueError("Invalid, repeated or incorrectly padded observations")


def _percentile(ordered, numerator, denominator):
    i, r = divmod((len(ordered) - 1) * numerator, denominator)
    return ordered[i] + (ordered[i + 1] - ordered[i]) * (r / denominator)


def _summary(raw):
    out = np.empty((2, 3, 6))
    for group, regimes in enumerate((slice(0, 3), slice(3, 4))):
        for arm in range(3):
            idx = (slice(None), regimes, slice(None), arm)
            wall = np.sort(raw["wall"][idx].ravel())
            count = raw["counts"][idx]
            out[group, arm] = (
                wall.sum() / len(wall),
                raw["cpu"][idx].sum() / len(wall),
                _percentile(wall, 1, 2),
                _percentile(wall, 19, 20),
                count.mean(),
                3 + np.count_nonzero(count == 9) / len(wall),
            )
    return out


def _ratios(totals):
    # Last axes are path and clock. Pool nanoseconds before dividing.
    selective = totals[..., 2, :]
    return np.concatenate([selective / totals[..., j, :] for j in (1, 0)], axis=-1)


def check(ref, raw, score):
    _validate(ref, raw)
    summary = _summary(raw)
    by_layout = np.stack(
        [raw[key][:, :3].sum(axis=(1, 2)) for key in ("wall", "cpu")], axis=-1
    )
    ratio = _ratios(by_layout.sum(axis=0))
    # Preserve all maps, paths and clocks under each resampled layout.
    draws = np.random.default_rng(913905).integers(16, size=(4096, 16))
    weights = np.stack([np.bincount(row, minlength=16) for row in draws])
    totals = (weights @ by_layout.reshape(16, 6)).reshape(-1, 3, 2)
    ordered = np.sort(_ratios(totals), axis=0)
    ci = np.stack([_percentile(ordered, q, 40) for q in (1, 39)], axis=-1)
    passed = (
        max(ratio[:2]) <= 0.90
        and max(ci[:2, 1]) < 1
        and summary[0, 2, 3] <= 1.05 * summary[0, 1, 3]
    )
    for key, expected in (("summary", summary), ("ratio", ratio), ("ci", ci)):
        measured = np.asarray(score[key])
        if measured.shape != expected.shape or measured.dtype.kind != "f":
            raise ValueError(f"Invalid {key} table")
        np.testing.assert_allclose(
            measured, expected, rtol=1e-12, atol=1e-12, equal_nan=False, err_msg=key
        )
    flag = np.asarray(score["passed"])
    if flag.shape != () or flag.dtype.kind != "b":
        raise ValueError("Expected one boolean cost decision")
    np.testing.assert_equal(flag.item(), bool(passed))
    return {"reproduced": np.array(True)}


def report():
    return {
        "run": 9140,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9135, 9138, 9139)],
        "layout": "Reproduced R9135 observations and decisions, balanced orders, "
        "storage, timing summaries, paired layout intervals and cost criterion.",
    }, check(prev.read(9135), data.read(9138), data.read(9139))


if __name__ == "__main__":
    data.io.save(data.file(9140, "verify"), *report())
