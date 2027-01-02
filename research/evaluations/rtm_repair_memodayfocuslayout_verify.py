"""R9294. Validate projection layouts, full states and paired throughput claims."""

import numpy as np
import rtm_repair_memodayfocuslayout_measure as m
from rtm_repair_memodayfocuscost_verify import _reference
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal


def _schema(raw, order=929201):
    for key, shape, dtype in (
        ("wall", (24, 9), np.int64),
        ("cpu", (24, 9), np.int64),
        ("order", (24, 9), np.int64),
        ("prep", (9,), np.int64),
        ("size", (9,), np.int64),
        ("common", (3,), np.int64),
        ("scores", (26, 9, 2, 64, 4), np.float32),
        ("pred", (26, 9, 2, 64, 4), np.bool_),
        ("states", (3, 2, 64, 4, 1024), np.float32),
        ("layout", (3, 2, 2, 4), np.int64),
    ):
        if raw[key].shape != shape or raw[key].dtype != dtype:
            raise ValueError(f"Invalid layout measurement {key}")
    if any((raw[key] <= 0).any() for key in ("wall", "cpu", "prep")):
        raise ValueError("Expected positive nanosecond durations")
    if "packNs" in raw and (
        raw["packNs"].shape or raw["packNs"].dtype != np.int64 or raw["packNs"] <= 0
    ):
        raise ValueError("Invalid input packing time")
    rng = np.random.default_rng(order)
    for row in raw["order"]:
        eq(row, rng.permutation(9))
    if not np.isfinite(raw["scores"]).all() or not np.isfinite(raw["states"]).all():
        raise ValueError("Nonfinite readout or restored state")
    eq(raw["pred"], raw["scores"] > 0)


def _layout(layout):
    before, projected = layout[:, 0], layout[:, 1]
    eq(before, np.broadcast_to(before[0], before.shape))
    eq(projected[0], before[0])
    shape, strides = before[0]
    eq(shape, [2, 64, 4, 3584])
    # A dense input may have nonstandard strides. Walk fastest to slowest
    # dimension to rule out overlapping or missing elements without imposing C order.
    width = 1
    for axis in np.argsort(strides):
        eq(strides[axis], width)
        width *= shape[axis]
    for blocks, (matrix, step) in zip((1, 2), projected[1:], strict=True):
        eq(matrix, [0, 0, 512 // blocks, 3584])
        eq(step, [0, 0, 3584, 1])
        eq(blocks * matrix[2] * matrix[3], width)


def _quality(bank, heads, panel, policy, prior, raw):
    # Reuse the original seven-reader audit on just its input columns. It
    # reconstructs the evidence, unique addresses, targets and reference heads.
    original = {
        "common": raw["common"],
        "size": raw["size"][:7],
        "scores": raw["scores"][:, :7],
        "pred": raw["pred"][:, :7],
    }
    hits, errors, stable = _reference(bank, heads, panel, policy, prior, original)
    eq(raw["size"][7:], raw["size"][0])
    hits = np.r_[hits, hits[0], hits[0]]
    reference = policy["scores"][:, 0]
    pred = policy["pred"][:, 0]
    for arm in (7, 8):
        y = raw["scores"][:, arm]
        estimate = raw["pred"][:, arm]
        maximum = 0.0
        for row, phase in enumerate([0] * 24 + [1, 2]):
            maximum = max(maximum, np.abs(y[row] - reference[phase]).max())
            stable &= np.array_equal(estimate[row], pred[phase])
        stable &= np.array_equal(y[0], y[-1]) and np.array_equal(
            estimate[0], estimate[-1]
        )
        errors = np.append(errors, maximum)
    state_error = np.array(
        [
            np.max(np.abs(state.astype(np.float64) - panel["h"]))
            for state in raw["states"]
        ]
    )
    stable &= (errors <= 1e-4).all() and (state_error <= 1e-4).all()
    return hits, errors, state_error, stable


def _cost(raw, hits, stable, resample=929301):
    wall = raw["wall"]
    elapsed = wall.sum(axis=0)
    draws = np.random.default_rng(resample).integers(24, size=(4096, 24))
    counts = np.stack([np.bincount(row, minlength=24) for row in draws])
    # Row zero uses each round once. The other rows preserve the same
    # multiplicity across all nine readers for each resampled round.
    totals = np.vstack([elapsed, counts @ wall])
    original, folded, flat, split = totals[:, [0, 6, 7, 8]].T
    contrasts = np.column_stack(
        (
            (original - split) / original,
            (original - flat) / original,
            (hits[8] * totals[:, 2:6]) / (hits[2:6] * split[:, None]),
            (split - folded) / split,
        )
    )
    ordered = np.sort(contrasts[1:], axis=0)
    ci = np.column_stack([_percentile(ordered, q, 40) for q in (1, 39)])
    times = np.sort(wall, axis=0)
    return {
        "medianMs": (times[11] + times[12]) / 2e6,
        "p95Ms": _percentile(times, 19, 20) / 1e6,
        "cpuMs": raw["cpu"].sum(0) / 24e6,
        "rate": hits * 24e9 / elapsed,
        "hits": hits,
        "effect": contrasts[0],
        "ci": ci,
        "stable": np.asarray(stable),
        "superior": np.asarray(stable and (ci[2:6, 0] > 1).all()),
        "reduced": np.asarray(
            stable and 10 * elapsed[8] <= 9 * elapsed[0] and ci[0, 0] > 0
        ),
    }


def check(
    bank, heads, panel, policy, prior, raw, score, *, order=929201, resample=929301
):
    _schema(raw, order)
    _layout(raw["layout"])
    hits, errors, state_error, stable = _quality(bank, heads, panel, policy, prior, raw)
    expected = _cost(raw, hits, stable, resample) | {
        "maxError": errors,
        "stateError": state_error,
    }
    for key, value in expected.items():
        actual = score[key]
        if actual.shape != value.shape or actual.dtype != value.dtype:
            raise ValueError(f"Invalid projection summary {key}")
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
            for key in ("maxError", "stateError", "ci", "stable", "superior", "reduced")
        },
    }


def report():
    stages = (9267, 9269, 9270, 9271, 9272)
    return {
        "run": 9294,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (*stages, 9292, 9293)],
        "layout": "Verified tensor dimensions and strides, all three full state arrays, nine reader outputs and storage, restoration, paired timing intervals and both efficiency decisions.",
    }, check(*(m.focus.read(n) for n in stages), m.read(9292), m.read(9293))


if __name__ == "__main__":
    m.io.save(m.file(9294, "verify"), *report())
