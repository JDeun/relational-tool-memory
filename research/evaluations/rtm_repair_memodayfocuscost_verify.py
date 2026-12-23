"""R9291. Check the shared inputs, decisions and elapsed cost of seven readers."""

import numpy as np
import rtm_repair_memodayfocuscost_measure as m
from rtm_repair_memodayfocuspair_panel import _direction, _labels
from rtm_repair_memodayfocuspair_verify import ARMS, _capture, _decisions
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal
PATHS = ("shared", "off", "direct", "post", "concat", "postConcat", "shared")


def _schema(raw):
    for key, shape, dtype in (
        ("wall", (24, 7), np.int64),
        ("cpu", (24, 7), np.int64),
        ("order", (24, 7), np.int64),
        ("prep", (7,), np.int64),
        ("size", (7,), np.int64),
        ("common", (3,), np.int64),
        ("scores", (26, 7, 2, 64, 4), np.float32),
        ("pred", (26, 7, 2, 64, 4), np.bool_),
    ):
        if raw[key].shape != shape or raw[key].dtype != dtype:
            raise ValueError(f"Invalid reader measurement {key}")
    if any((raw[key] <= 0).any() for key in ("wall", "cpu", "prep")):
        raise ValueError("Expected positive elapsed, CPU and preparation times")
    rng = np.random.default_rng(928901)
    for row in raw["order"]:
        eq(row, rng.permutation(7))
    if not np.isfinite(raw["scores"]).all():
        raise ValueError("Nonfinite readout")
    eq(raw["pred"], raw["scores"] > 0)


def _reference(bank, heads, panel, policy, prior, raw):
    index = bank["index"]
    labels = _labels(index, 926702)
    signs = _direction(bank)
    if not _capture(panel, index, signs):
        raise ValueError("Invalid original state diagnostics")
    decisions = _decisions(panel, heads, signs, policy)

    # Count one row per question and report, even when both incident edges use it.
    addresses = 4 * np.arange(64)[:, None, None] + index
    keys, occurrences = np.unique(addresses, return_counts=True)
    eq(keys, np.arange(256))
    eq(occurrences, 2)
    x = panel["x"]
    eq(
        raw["common"],
        [len(keys) * x.shape[-1] * x.itemsize, addresses.nbytes, signs[0].size],
    )
    # Prepared coefficients use one slope per input and an intercept per language.
    # The score-only implementation additionally contracts the down projection.
    sizes = []
    for path in PATHS:
        key = "shared" if path == "off" else path
        width = 2048 if key in ("concat", "postConcat") else 1024
        eq(heads[key + "_w"].shape, (2, width))
        eq(heads[key + "_bias"].shape, (2,))
        sizes.append(2 * (width + 1) * np.dtype(np.float32).itemsize)
    sizes[-1] += 2 * 3584 * np.dtype(np.float32).itemsize
    eq(raw["size"], sizes)

    targets = np.stack(
        [np.where(row[:, None] > 0, labels[..., 0], labels[..., 1]) for row in signs[0]]
    )
    correct = np.count_nonzero(decisions == targets, axis=(2, 3, 4))
    eq(prior["hits"], correct)
    arms = [ARMS.index(name) for name in PATHS]
    errors = np.zeros(7, dtype=np.float64)
    matches = True
    for i, phase in enumerate([0] * 24 + [1, 2]):
        delta = raw["scores"][i] - policy["scores"][phase, arms]
        errors = np.maximum(errors, np.abs(delta).reshape(7, -1).max(axis=1))
        matches &= np.array_equal(raw["pred"][i], decisions[phase, arms])
    restored = all(
        np.array_equal(raw[key][0], raw[key][-1]) for key in ("scores", "pred")
    )
    stable = matches and restored and (errors <= 1e-4).all()
    return correct[0, arms], errors, stable


def _cost(raw, hits, stable):
    wall = raw["wall"]
    elapsed = wall.sum(axis=0)
    rate = hits * (24 * 1e9) / elapsed
    effect = np.r_[rate[0] / rate[2:6], (elapsed[0] - elapsed[6]) / elapsed[0]]
    # The same multiplicities apply to every arm of a resampled repetition.
    draws = np.random.default_rng(929001).integers(24, size=(4096, 24))
    freq = np.stack([np.bincount(row, minlength=24) for row in draws])
    sums = freq @ wall
    ratios = (hits[0] * sums[:, 2:6]) / (hits[2:6] * sums[:, :1])
    saving = (sums[:, 0] - sums[:, 6]) / sums[:, 0]
    ordered = np.sort(np.column_stack((ratios, saving)), axis=0)
    ci = np.column_stack([_percentile(ordered, q, 40) for q in (1, 39)])
    times = np.sort(wall, axis=0)
    return {
        "hits": hits,
        "medianMs": (times[11] + times[12]) / 2e6,
        "p95Ms": _percentile(times, 19, 20) / 1e6,
        "cpuMs": raw["cpu"].sum(0) / 24e6,
        "rate": rate,
        "effect": effect,
        "ci": ci,
        "stable": np.asarray(stable),
        "superior": np.asarray(stable and (ci[:4, 0] > 1).all()),
        "reduced": np.asarray(
            stable and 10 * elapsed[6] <= 9 * elapsed[0] and ci[4, 0] > 0
        ),
    }


def check(bank, heads, panel, policy, prior, raw, score):
    _schema(raw)
    hits, errors, stable = _reference(bank, heads, panel, policy, prior, raw)
    expected = _cost(raw, hits, stable) | {"maxError": errors}
    for key, value in expected.items():
        actual = score[key]
        if actual.shape != value.shape or actual.dtype != value.dtype:
            raise ValueError(f"Invalid cost statistic {key}")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, value, atol=1e-12, rtol=1e-12, equal_nan=False, err_msg=key
            )
        else:
            eq(actual, value, err_msg=key)
    return {
        "reproduced": np.asarray(True),
        **{
            key: expected[key]
            for key in ("maxError", "ci", "stable", "superior", "reduced")
        },
    }


def report():
    stages = (9267, 9269, 9270, 9271, 9272)
    return {
        "run": 9291,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (*stages, 9289, 9290)],
        "layout": "Verified repeated input addresses, storage, source routing, all 26 score and decision batches, exact restoration, elapsed and CPU statistics and paired timing bounds.",
    }, check(*(m.focus.read(n) for n in stages), m.read(9289), m.read(9290))


if __name__ == "__main__":
    m.io.save(m.file(9291, "verify"), *report())
