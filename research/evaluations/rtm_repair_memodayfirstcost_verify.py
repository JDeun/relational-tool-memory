"""R9247. Independently replay first-pass and repeated reader cost accounting."""

import numpy as np
import rtm_repair_memodayfirstcost_measure as m
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal
ARMS = (0, 1, 3, 4)


def _measurements(heads, raw):
    shape = (32, 5, 4)
    for key, size in (
        ("sites", (32,)),
        ("order", shape),
        ("common", (32,)),
        ("commonCPU", (32,)),
        ("wall", shape),
        ("cpu", shape),
        ("shared", ()),
        ("rss", ()),
        ("heads", (4,)),
    ):
        a = raw[key]
        if a.shape != size or a.dtype.kind not in "iu":
            raise ValueError(f"Invalid integer measurements for {key}")
        if key not in ("sites", "order") and (a <= 0).any():
            raise ValueError(f"Expected positive {key}")
    rng = np.random.default_rng(924501)
    eq(raw["sites"], rng.permutation(32))
    # Orders are stored under the natural site ID, not the execution rank.
    for site in range(32):
        for repeat in range(5):
            eq(raw["order"][site, repeat], rng.permutation(4))
    eq(raw["shared"], 3 * 8 * 1024 * np.dtype(np.float32).itemsize)
    names = ("alone", "alone", "concat", "post")
    fields = ("loc", "sd", "w", "bias")
    eq(raw["heads"], [sum(heads[f"{k}_{v}"].nbytes for v in fields) for k in names])
    scores = raw["scores"]
    if (
        scores.shape != (*shape, 2, 8)
        or scores.dtype != np.float64
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite float64 scores from every timed readout")


def _decisions(policy, prior, labels, scores):
    ref = policy["scores"][0, ARMS]
    pred = policy["pred"][0, ARMS]
    eq(pred, ref > 0)
    if not np.isfinite(ref).all():
        raise ValueError("Invalid reference scores")
    signs = policy["direction"][0]
    select = (signs < 0).astype(int)
    target = labels[np.arange(64)[None, :, None], np.arange(4), select[..., None]]
    # Keep both institutions and languages together under every sampled site.
    hits = (pred == target).reshape(4, 2, 32, 8).sum((1, 3)).T
    eq(hits.sum(0), prior["hits"][0, ARMS])
    observed = scores.transpose(1, 2, 3, 0, 4).reshape(5, 4, 2, 64, 4)
    error = np.abs(observed - ref).max(axis=(0, 2, 3, 4))
    mismatch = np.count_nonzero((observed > 0) != pred, axis=(0, 2, 3, 4))
    return hits, {
        "hits": hits.sum(0),
        "maxError": error,
        "mismatch": mismatch,
        "valid": (error <= 1e-4) & (mismatch == 0),
    }


def _paired_ci(hits, wall):
    draws = np.random.default_rng(924601).integers(32, size=(4096, 32))
    multiplicity = np.stack([np.bincount(row, minlength=32) for row in draws])
    correct = multiplicity @ hits
    elapsed = (multiplicity @ wall).astype(float)
    # Ratio of pooled throughputs, using the very same resampled sites
    # for both readers and for both timing conditions.
    numer = correct[:, :1] * elapsed[..., 2:]
    denom = correct[:, 2:] * elapsed[..., :1]
    if (denom <= 0).any():
        raise ValueError("Undefined resampled throughput ratio")
    ordered = np.sort(numer / denom - 1, axis=1).swapaxes(0, 1)
    return np.stack([_percentile(ordered, q, 40) for q in (1, 39)], axis=-1)


def _clock(total, times):
    median = np.sort(times, axis=1)[:, 2]
    return np.stack((median + total[:, None], median))


def check(heads, policy, prior, labels, raw, score):
    _measurements(heads, raw)
    hits, expected = _decisions(policy, prior, labels, raw["scores"])
    wall = _clock(raw["common"], raw["wall"])
    cpu = _clock(raw["commonCPU"], raw["cpu"])
    seconds = wall.sum(1) * 1e-9
    good = hits.sum(0) / seconds
    ci = _paired_ci(hits, wall)
    wins = expected["valid"].all() & (ci[..., 0] > 0).all(1)
    # Average time per read amortizes exactly one common pass.
    reads = np.array([1, 10, 100, 1000])[:, None]
    per_read = seconds[1] + (raw["common"].sum() * 1e-9) / reads
    expected.update(
        seconds=seconds,
        cpuSeconds=cpu.sum(1) * 1e-9,
        p95ms=_percentile(np.sort(wall, axis=1).swapaxes(0, 1), 19, 20) * 1e-6,
        rate=512 / seconds,
        good=good,
        relative=good[:, :1] / good[:, 2:] - 1,
        ci=ci,
        wins=wins,
        repeatGood=hits.sum(0) / per_read,
    )
    for key, value in expected.items():
        found = score[key]
        if found.shape != value.shape or found.dtype.kind != value.dtype.kind:
            raise ValueError(f"Invalid {key} summary")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                found, value, rtol=1e-12, atol=1e-12, equal_nan=False, err_msg=key
            )
        else:
            eq(found, value, err_msg=key)
    return {"reproduced": np.asarray(True), "wins": wins}


def report():
    return {
        "run": 9247,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9225, 9239, 9240, 9245, 9246)],
        "layout": "Verified order, state and reader sizes, repeated scores, site hits, clocks, amortized throughput and paired first-pass and reuse intervals.",
    }, check(
        m.only.gate.read(9225),
        m.only.read(9239),
        m.only.read(9240),
        m.only.pairing()[1],
        m.read(9245),
        m.read(9246),
    )


if __name__ == "__main__":
    m.io.save(m.file(9247, "verify"), *report())
