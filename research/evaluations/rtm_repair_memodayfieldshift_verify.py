"""R9276. Reconstruct field histories, live choices and paired timing criteria."""

import numpy as np
import rtm_repair_memodayfieldshift_measure as m
from rtm_repair_memodayfocuspair_panel import _direction
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal


def _schema(raw):
    eq(
        m.ARMS,
        ("random", "first", "uncertain", "mixed", "hold", "copy", "history", "full"),
    )
    eq(m.REGIMES, ("retained", "partial", "independent"))
    grid = (64, 3, 64)
    for key, size, dtype in (
        ("past", (16,), np.uint8),
        ("train", (64, 16, 16, 2), np.uint8),
        ("change", (*grid, 16, 2), np.uint8),
        ("sequence", (*grid, 4), np.int8),
        ("ties", (64, 64, 16), np.int8),
        ("sites", (*grid, 4, 4), np.int8),
        ("bits", (*grid, 4, 20), np.uint8),
        ("calls", (*grid, 4), np.int8),
        ("wall", (*grid, 4), np.int64),
        ("cpu", (*grid, 4), np.int64),
        ("decision", (*grid, 8, 16), np.uint8),
        ("full", (*grid, 16), np.uint8),
    ):
        a = raw[key]
        if a.shape != size or a.dtype != dtype:
            raise ValueError(f"Invalid {key} shape or dtype")
    eq(raw["calls"], 2)
    for key in ("wall", "cpu"):
        if (raw[key] <= 0).any():
            raise ValueError(f"Missing {key} nanoseconds")
    rng = np.random.default_rng(927504)
    order = np.stack([rng.permutation(4) for _ in range(64 * 3 * 64)])
    eq(raw["sequence"].reshape(-1, 4), order)


def _history(i, observed):
    rng = np.random.default_rng(9275000 + i)
    kinds = rng.permutation(np.repeat(np.arange(4), 4))
    expected = np.array([[1, 7], [7, 1], [1, 1], [4, 4]])[kinds]
    records = np.zeros_like(observed)
    for site in range(16):
        first = rng.permutation(np.repeat([0, 1], 8))
        records[:, site, 0] = first
        for bit in (0, 1):
            events = np.arange(8) < expected[site, bit]
            records[first == bit, site, 1] = rng.permutation(events)
    eq(observed, records)
    # Learn only from observed training responses, never from type IDs.
    a, b = observed.transpose(2, 0, 1)
    counts = np.column_stack([((a == bit) & (b == 1)).sum(0) for bit in (0, 1)])
    eq(counts, expected)
    return counts


def _maps(i, counts, change, full):
    rng = np.random.default_rng(9275100 + i)
    first = rng.integers(2, size=(64, 16))
    draw = rng.integers(8, size=(64, 16))
    altered = rng.permutation(16)[:4]
    threshold = counts[np.arange(16), first]
    shifted = threshold.copy()
    shifted[:, altered] = 8 - shifted[:, altered]
    second = np.stack((draw < threshold, draw < shifted, draw < 4))
    eq(change[..., 0], np.broadcast_to(first, second.shape))
    eq(change[..., 1], second)
    eq(full, second)
    return first, second


def _choose(i, first, counts, ties):
    rng = np.random.default_rng(9275200 + i)
    eq(ties, np.stack([rng.permutation(16) for _ in range(64)]))
    learned = counts[np.arange(16), first]
    uncertainty = np.minimum(learned, 8 - learned)
    sites = np.empty((64, 4, 4), int)
    for j, row in enumerate(ties):
        # Stable sorts preserve the same random priorities for every tie.
        rank = row.tolist()
        changed = sorted(rank, key=first[j].__getitem__, reverse=True)
        uncertain = sorted(rank, key=uncertainty[j].__getitem__, reverse=True)
        remaining = [s for s in rank if s not in uncertain[:2]]
        certain = sorted(remaining, key=uncertainty[j].__getitem__)
        sites[j] = rank[:4], changed[:4], uncertain[:4], uncertain[:2] + certain[:2]
    return sites, learned > 4


def _trace(raw, i):
    counts = _history(i, raw["train"][i])
    first, second = _maps(i, counts, raw["change"][i], raw["full"][i])
    chosen, history = _choose(i, first, counts, raw["ties"][i])
    # The three regimes share the first observation. All sites are fixed
    # before seeing any second-field response.
    sites = np.broadcast_to(chosen, (3, 64, 4, 4))
    eq(raw["sites"][i], sites)
    bits = raw["bits"][i]
    eq(bits[..., :16], np.broadcast_to(first[:, None, :], bits[..., :16].shape))
    eq(bits[..., 16:], np.take_along_axis(second[:, :, None, :], sites, axis=-1))
    corrected = np.broadcast_to(history[:, None, :], (3, 64, 4, 16)).copy()
    np.put_along_axis(corrected, sites, bits[..., 16:], axis=-1)
    decision = raw["decision"][i]
    eq(decision[:, :, :4], corrected)
    eq(decision[:, :, 4], 0)
    eq(decision[:, :, 5], np.broadcast_to(first, second.shape))
    eq(decision[:, :, 6], np.broadcast_to(history, second.shape))
    eq(decision[:, :, 7], second)
    return (decision == second[:, :, None, :]).sum((1, 3))


def _summary(raw, totals):
    # One resampled unit contains all 64 maps and all eight choices.
    delta = totals[:, :, 1:4] - totals[:, :, :1]
    draws = np.random.default_rng(927601).integers(64, size=(4096, 64))
    weights = np.stack([np.bincount(ids, minlength=64) for ids in draws])
    sampled = (weights @ delta.reshape(64, 9)).reshape(4096, 3, 3)
    ordered = np.sort(sampled, axis=0) / (64 * 64)
    ci = np.stack([_percentile(ordered, q, 40) for q in (1, 39)], axis=-1)
    gain = delta.sum(0) / (64 * 64)
    wall = raw["wall"].sum((0, 2))
    cpu = raw["cpu"].sum((0, 2))
    times = np.sort(raw["wall"].transpose(0, 2, 1, 3).reshape(-1, 3, 4), axis=0)
    adopt = gain[0, 1] >= 0.5 and ci[0, 1, 0] > 0 and 4 * wall[0, 2] <= 5 * wall[0, 0]
    candidate = adopt and (gain[1:, 1] >= -0.25).all()
    return {
        "hits": totals.sum(0) / (64 * 64),
        "gain": gain,
        "ci": ci,
        "wallUs": wall / (64 * 64 * 1000),
        "cpuUs": cpu / (64 * 64 * 1000),
        "p95Us": _percentile(times, 19, 20) / 1000,
        "adopt": np.asarray(adopt),
        "candidate": np.asarray(candidate),
    }


def check(bank, raw, score):
    _schema(raw)
    eq(raw["past"], _direction(bank)[0, 0, ::4] > 0)
    totals = np.stack([_trace(raw, i) for i in range(64)])
    expected = _summary(raw, totals)
    for key, value in expected.items():
        if score[key].shape != value.shape or score[key].dtype != value.dtype:
            raise ValueError(f"Invalid {key} summary")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=1e-12, atol=1e-10, equal_nan=False, err_msg=key
            )
        else:
            eq(score[key], value, err_msg=key)
    return {
        "reproduced": np.asarray(True),
        **{k: expected[k] for k in ("gain", "ci", "adopt", "candidate")},
    }


def report():
    return {
        "run": 9276,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9274, 9275)],
        "layout": "Reconstructed paired field histories, common maps, query priorities and responses, eight decisions, history intervals, timings and transfer criteria.",
    }, check(m.focus.read(9267), m.read(9274), m.read(9275))


if __name__ == "__main__":
    m.io.save(m.file(9276, "verify"), *report())
