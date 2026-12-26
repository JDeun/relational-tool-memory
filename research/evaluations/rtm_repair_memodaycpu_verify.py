"""R8656. Rejoin the pinned delivery records and recount CPU and RTM costs."""

import math

import numpy as np
import rtm_repair_memodaycpu_data as data


def _percentile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lo = math.floor(position)
    return ordered[lo] + (ordered[math.ceil(position)] - ordered[lo]) * (position - lo)


def _inputs(raw):
    for k, shape in (
        ("timedOrder", (32, 8)),
        ("wallNs", (11, 32)),
        ("cpuNs", (11, 32)),
        ("timedPred", (11, 32, 8)),
        ("margin", (11, 32, 8)),
        ("calls", ()),
        ("weights", ()),
        ("headBytes", ()),
    ):
        x = np.asarray(raw[k])
        dtype = np.float64 if k == "margin" else np.int64
        if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all():
            raise ValueError(f"Malformed CPU record {k}")
    if (
        (raw["wallNs"] <= 0).any()
        or (raw["cpuNs"] <= 0).any()
        or raw["calls"] != 2 * 8 * (4 + 11 * 32)
        or raw["weights"] <= 0
        or raw["headBytes"] <= 8 * (int(raw["weights"]) + 1)
    ):
        raise ValueError("Invalid counters or SQL budget")
    schedule = np.random.default_rng(858404).permutation(np.arange(256) % 32)
    np.testing.assert_array_equal(raw["timedOrder"], schedule.reshape(32, 8))
    return schedule


def _reference(schedule, pairs, frozen):
    """Read the true rule for each destination and the score for its arrival."""
    canonical = data.prior.permutation()[:256]
    target = np.empty(256, dtype=np.int64)
    lexical = np.empty_like(target)
    margin = frozen["score"][0, 0, 7, :256]
    for i, (policy, order) in enumerate(zip(canonical, schedule, strict=True)):
        a, b, destination = np.unravel_index(policy % 8, (2, 2, 2))
        target[i] = pairs[order, (a, b)[destination]]
        lexical[i] = pairs[order, int(margin[i] < 0)]
    for model in range(2):
        for seed in range(3):
            pinned = frozen["prediction"][model, seed, 8]
            np.testing.assert_array_equal(pinned[np.arange(256), schedule], lexical)
            np.testing.assert_array_equal(frozen["score"][model, seed, 7, :256], margin)
    return target, lexical, margin


def _internal(i, schedule, target, frozen, prior):
    """Accumulate reader zero directly from the corresponding device trace."""
    trace = data.prior.read(8643 + i)
    if trace["calls"] != 4 * 2 * 8 * (4 + 32):
        raise ValueError("Unexpected SQL count in the original matched run")
    np.testing.assert_array_equal(trace["timedOrder"].ravel(), schedule)
    pred = trace["timedPred"][:, 0].ravel()
    pinned = frozen["prediction"][i, 0, 0]
    np.testing.assert_array_equal(pred, pinned[np.arange(256), schedule])
    hits = int(np.count_nonzero(pred == target))
    elapsed = sum(round(float(t) * 1_000_000) for t in trace["time"][:, 0, 0]) / 1e9
    np.testing.assert_equal(hits, prior["cost_hits"][i, 0])
    np.testing.assert_allclose(
        [elapsed * 1000, hits / elapsed],
        [prior["cost_wallSum"][i, 0], prior["cost_correctPerSecond"][i, 0]],
        rtol=1e-12,
        atol=1e-10,
    )
    return hits, elapsed


def report():
    raw, score = data.read(8654), data.read(8655)
    schedule = _inputs(raw)
    pairs = data.prior.read(8642)["test"]
    frozen, prior = data.prior.read(8645), data.prior.read(8646)
    target, lexical, margin = _reference(schedule, pairs, frozen)
    np.testing.assert_array_equal(
        prior["target"][data.prior.permutation()[:256], schedule], target
    )
    hits = int(np.count_nonzero(lexical == target))
    errors = np.empty(11)
    for i in range(11):
        errors[i] = np.max(np.abs(raw["margin"][i].ravel() - margin))
        np.testing.assert_array_equal(raw["timedPred"][i].ravel(), lexical)
        np.testing.assert_array_equal(raw["margin"][i].ravel() >= 0, margin >= 0)
    if errors.max() > 1e-10:
        raise ValueError("Compiled lexical head changed the pinned margins")

    wall = raw["wallNs"].tolist()
    seconds = [sum(row) / 1e9 for row in wall]
    median = sorted(seconds)[5]
    speed = hits / median
    cpu = [sum(row) / (256 * 1e6) for row in raw["cpuNs"].tolist()]
    batches = [ns for row in wall for ns in row]
    batch_ms = [_percentile(batches, p) / 1e6 for p in (0.5, 0.95)]
    base = [_internal(i, schedule, target, frozen, prior) for i in range(2)]
    ratio = [median / duration for _, duration in base]
    throughput = [speed * duration / count for count, duration in base]
    passed = np.array(
        [
            hits >= count and time <= 0.5 and correct >= 2
            for (count, _), time, correct in zip(base, ratio, throughput, strict=True)
        ]
    )
    for key, value in (
        ("seconds", seconds),
        ("medianSeconds", median),
        ("cpuMsPerRequest", cpu),
        ("correctPerSecond", speed),
        ("batchMs", batch_ms),
        ("timeRatio", ratio),
        ("correctRatio", throughput),
    ):
        if score[key].shape != np.shape(value):
            raise ValueError(f"Incorrect summary shape for {key}")
        np.testing.assert_allclose(
            score[key], value, rtol=1e-12, atol=1e-12, err_msg=key
        )
    np.testing.assert_array_equal(
        score["hits"], np.asarray(hits, dtype=np.int64), strict=True
    )
    np.testing.assert_array_equal(
        score["passBoth"], np.asarray(passed.all()), strict=True
    )
    return {
        "run": 8656,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8642, 8643, 8644, 8645, 8646, 8654, 8655)],
        "layout": "All eleven predictions checked against pinned margins and dates. Reconstructed targets, sorted durations and original RTM timings.",
    }, {
        "marginError": errors,
        "hits": np.asarray(hits, dtype=np.int64),
        "rtmHits": np.array([count for count, _ in base], dtype=np.int64),
        "rtmSeconds": np.array([t for _, t in base]),
        "batchMs": np.asarray(batch_ms),
        "passed": passed,
        "passBoth": np.asarray(passed.all()),
    }


if __name__ == "__main__":
    data.io.save(data.file(8656, "verify"), *report())
