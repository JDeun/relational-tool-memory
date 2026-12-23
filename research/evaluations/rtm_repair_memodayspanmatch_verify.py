"""R9222. Check matched readout timings and accuracy across evidence updates."""

import numpy as np
import rtm_repair_memodayspanmatch_measure as m
from rtm_repair_memodayfoldcost_verify import _array, _percentile
from rtm_repair_memodaylater_verify import _paired
from rtm_repair_memodayspan_verify import _join, museum, studio

eq = np.testing.assert_array_equal


def _timing(raw):
    rng = np.random.default_rng(922001)
    order = _array(raw, "sequence", (24, 6), "iu")
    shifts = (np.arange(6)[None, :] - np.arange(6)[:, None]) % 6
    for block in order.reshape(4, 6, 6):
        eq(block, rng.permutation(6)[shifts])
    # One fp32 state per pair. Input storage is separate from the two
    # languages' fp64 reader parameters and from shared backbone weights.
    size = 64 * 4 * 1024 * 4
    eq(_array(raw, "inputBytes", (6,), "iu"), size * np.asarray([3, 1, 2, 3, 3, 3]))
    width = 1024 * np.asarray([1, 1, 1, 2, 2, 1])
    vectors = np.asarray([3, 3, 3, 3, 1, 3])  # Folded reader has no location or scale
    eq(_array(raw, "headBytes", (6,), "iu"), 2 * 8 * (width * vectors + 1))
    if _array(raw, "setup", (), "iu") <= 0:
        raise ValueError("Invalid reader preparation duration")
    clocks = []
    for name in ("wall", "cpu"):
        ns = _array(raw, name, (24, 6, 3), "iu")
        if np.any(ns <= 0):
            raise ValueError("Timing must include all rounds, arms and phases")
        clocks.append(ns.astype(float))
    return clocks


def _responses(bank, reference, labels, raw):
    text = np.asarray(museum + studio).reshape(64, 5)
    eq(bank["questions"], text[:, 0])
    truth = np.tile([1, 0, 1, 0], (64, 1))
    eq(labels, _paired(920601, text[:, 1:], truth, bank["reports"]))
    signs = _join(bank)
    eq(reference["direction"], signs)
    # Index the original clean assignment throughout the intervention.
    slots, reports = np.indices((64, 4))
    target = labels[slots, reports, (signs[0, ..., None] < 0).astype(int)]
    scores = _array(raw, "scores", (3, 6, 2, 64, 4), "f")
    original = _array(reference, "scores", (3, 8, 2, 64, 4), "f")
    eq(reference["pred"], original > 0)
    selected = original[:, [0, 1, 4, 5, 5, 6]]
    errors = np.abs(scores - selected).max(axis=(0, 2, 3, 4))
    differences = np.count_nonzero((scores > 0) != (selected > 0), axis=(0, 2, 3, 4))
    drift = _array(raw, "drift", (24, 6, 3), "f")
    changes = _array(raw, "changes", (24, 6, 3), "iu")
    if np.any(drift < 0) or np.any(changes < 0) or np.any(changes > 512):
        raise ValueError("Invalid repeat diagnostics")
    stable = (
        np.all(errors <= 1e-4)
        and not differences.any()
        and not drift.any()
        and not changes.any()
        and np.array_equal(scores[0], scores[2])
    )
    hits = ((scores > 0) == target).sum(axis=(2, 3, 4))
    return hits, stable, errors, differences


def _interval(times):
    """Find the paired medians from bootstrap multiplicities at each rank."""
    rows = np.random.default_rng(922101).integers(24, size=(4096, 24))
    multiplicity = np.stack([np.bincount(r, minlength=24) for r in rows])
    medians = []
    for arm in (3, 4):
        order = np.argsort(times[:, arm])
        cumulative = np.cumsum(multiplicity[:, order], axis=1)
        # Middle two values in each 24-round resample.
        indices = np.stack([(cumulative > i).argmax(1) for i in (11, 12)])
        medians.append(times[order[indices], arm].mean(0))
    savings = 1 - medians[1] / medians[0]
    return np.asarray([_percentile(savings, p, 40) for p in (1, 39)])


def verify(bank, reference, labels, raw, score):
    wall, cpu = _timing(raw)
    hits, stable, errors, differences = _responses(bank, reference, labels, raw)
    # The median of each round's summed duration need not equal the
    # sum of the three phase medians. Keep each three-phase round intact.
    summed = wall.sum(axis=-1)
    elapsed = _percentile(summed, 1, 2)
    total_hits = hits.sum(0)
    saving = 1 - elapsed[4] / elapsed[3]
    ci = _interval(summed)
    values = {
        "totalMs": elapsed / 1e6,
        "wallMs": _percentile(wall, 1, 2) / 1e6,
        "cpuMs": _percentile(cpu, 1, 2) / 1e6,
        "p95Ms": _percentile(wall, 19, 20) / 1e6,
        "rate": 1e9 * total_hits / elapsed,
        "saving": np.asarray(saving),
        "maxDiff": np.asarray(errors.max()),
        "ci": ci,
    }
    eq(_array(score, "mismatch", (), "iu"), differences.sum())
    eq(_array(score, "hits", (3, 6), "iu"), hits)
    for key, value in values.items():
        np.testing.assert_allclose(
            _array(score, key, value.shape, "f"),
            value,
            atol=1e-10,
            rtol=1e-12,
            equal_nan=False,
            err_msg=key,
        )
    faster = stable and saving >= 0.1 and ci[0] > 0
    dominates = stable and total_hits[3] > total_hits[0] and elapsed[3] <= elapsed[0]
    # With common added time C >= 0, the sign of the rate difference is
    # the sign of intercept + slope * C after cross-multiplication.
    slope = total_hits[3] - total_hits[0]
    intercept = total_hits[3] * elapsed[0] - total_hits[0] * elapsed[3]
    if dominates and not (slope > 0 and intercept > 0):
        raise ValueError("Common-overhead claim is not supported")
    if stable:
        eq(hits[:, 3], hits[:, 4])
    flags = {"stable": stable, "faster": faster, "dominates": dominates}
    for key, value in flags.items():
        eq(_array(score, key, (), "b"), value)
    return {
        "reproduced": np.asarray(True),
        "maxError": errors,
        "mismatch": differences,
        "ci": ci,
        **{k: np.asarray(v) for k, v in flags.items()},
    }


def report():
    return {
        "run": 9222,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9206, 9210, 9220, 9221)],
        "layout": "Seeded rotations, retained states, reader storage, reference and repeated decision diagnostics, clean targets, clock percentiles, paired median-ratio interval and common-overhead comparison.",
    }, verify(
        m.span.read(9206),
        m.span.read(9210),
        m.span.pairing()[1],
        m.read(9220),
        m.read(9221),
    )


if __name__ == "__main__":
    m.io.save(m.file(9222, "verify"), *report())
