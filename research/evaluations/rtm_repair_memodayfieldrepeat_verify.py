"""R9288. Replay four fresh blocks and audit whole-history replication criteria."""

import numpy as np
import rtm_repair_memodayfieldrepeat_measure as m
from rtm_repair_memodayconfirmfield_verify import _trace
from rtm_repair_memodayfocuspair_panel import _direction
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal


def _schema(raw, seed=928604):
    eq(m.base.ARMS, ("uncertain", "one", "two", "balanced", "clipped"))
    eq(m.base.prev.REGIMES, ("retained", "permanent", "transient", "independent"))
    grid = (256, 4, 64, 5)
    for key, shape, dtype in (
        ("past", (16,), np.uint8),
        ("train", (256, 16, 16, 2), np.uint8),
        ("change", (256, 4, 64, 16, 2), np.uint8),
        ("ties", (256, 64, 16), np.int8),
        ("sequence", grid, np.int8),
        ("sites", (*grid, 4), np.int8),
        ("bits", (*grid, 20), np.uint8),
        ("decision", (*grid, 16), np.uint8),
        ("prior", (*grid, 16), np.int8),
        ("calls", grid, np.int8),
        ("wall", grid, np.int64),
        ("cpu", grid, np.int64),
    ):
        if raw[key].shape != shape or raw[key].dtype != dtype:
            raise ValueError(f"Invalid replication array {key}")
    eq(raw["calls"], 2)
    if np.any(raw["wall"] <= 0) or np.any(raw["cpu"] <= 0):
        raise ValueError("Expected positive elapsed and CPU durations")
    # One execution stream spans the four blocks without resetting at their edges.
    rng = np.random.default_rng(seed)
    for sequence in raw["sequence"]:
        expected = np.stack([rng.permutation(5) for _ in range(4 * 64)])
        eq(sequence.reshape(-1, 5), expected)


def _sample(hits, rng):
    """Pair all policy comparisons before drawing histories with replacement."""
    n = len(hits)
    totals = hits.sum(axis=2, dtype=np.int64)
    retained, permanent = totals[:, 0], totals[:, 1]
    delta = []
    for arm in (2, 3):
        delta.extend(
            (
                permanent[:, arm] - permanent[:, 0],
                retained[:, arm] - retained[:, 0],
                retained[:, arm] - retained[:, 1],
                permanent[:, arm] - permanent[:, 1],
            )
        )
    # Give the 16-step recovery comparison the same denominator as the others.
    last = hits[:, 2, -16:].sum(axis=1, dtype=np.int64)
    delta.extend((4 * (last[:, 4] - last[:, 2]), permanent[:, 4] - permanent[:, 2]))
    contrasts = np.column_stack(delta)
    indices = rng.integers(n, size=(4096, n))
    counts = np.stack([np.bincount(row, minlength=n) for row in indices])
    ordered = np.sort(counts @ contrasts, axis=0) / (64 * n)
    interval = np.stack([_percentile(ordered, q, 40) for q in (1, 39)], axis=-1)
    return totals.sum(0) / (64 * n), contrasts.sum(0) / (64 * n), interval


def _summary(raw, hits, seed=928701):
    rng = np.random.default_rng(seed)
    samples = [_sample(group, rng) for group in (hits, *np.split(hits, 4))]
    averages, effect, ci = (np.stack(values) for values in zip(*samples, strict=True))
    # Index zero is the pooled estimate. Columns compare two and balanced.
    gains = effect[:, :8].reshape(5, 2, 4)
    lower = ci[:, :8, 0].reshape(5, 2, 4)
    adopt = (
        (gains[..., 0] >= 0.5)
        & (lower[..., 0] > 0)
        & (gains[..., 1] >= -0.5)
        & (lower[..., 2] > 0)
        & (gains[..., 3] >= -0.25)
    )
    robust = adopt & (lower[..., 1] >= -0.5) & (lower[..., 3] >= -0.25)
    replicated = adopt[0] & (adopt[1:].sum(0) >= 3)
    recover = (effect[:, 8] >= 0.25) & (ci[:, 8, 0] > 0) & (effect[:, 9] >= -0.25)
    clocks = raw["wall"].transpose(0, 2, 1, 3).reshape(-1, 4, 5)
    return {
        "hits": averages,
        "effect": effect,
        "ci": ci,
        "adopt": adopt,
        "robust": robust,
        "replicated": replicated,
        "recover": recover,
        "wallUs": clocks.sum(0) / (len(clocks) * 1000),
        "cpuUs": raw["cpu"].sum((0, 2)) / (len(clocks) * 1000),
        "p95Us": _percentile(np.sort(clocks, axis=0), 19, 20) / 1000,
    }


def check(bank, raw, score, *, order=928604, resample=928701, offset=1600, gap=0):
    _schema(raw, order)
    eq(raw["past"], _direction(bank)[0, 0, ::4] > 0)
    hits = np.stack(
        [_trace(raw, i, offset=offset + gap * (i // 64)) for i in range(256)]
    )
    expected = _summary(raw, hits, resample)
    for key, value in expected.items():
        actual = score[key]
        if actual.shape != value.shape or actual.dtype != value.dtype:
            raise ValueError(f"Invalid replication summary {key}")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, value, atol=1e-10, rtol=1e-12, equal_nan=False, err_msg=key
            )
        else:
            eq(actual, value, err_msg=key)
    return {
        "reproduced": np.asarray(True),
        **{
            key: expected[key]
            for key in ("effect", "ci", "adopt", "robust", "replicated", "recover")
        },
    }


def report():
    return {
        "run": 9288,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9286, 9287)],
        "layout": "Replayed 256 histories, response logs, prior evidence and decisions. Verified overall timing, paired intervals, loss bounds and replication across four contiguous blocks.",
    }, check(m.base.prev.base.focus.read(9267), m.read(9286), m.read(9287))


if __name__ == "__main__":
    m.io.save(m.file(9288, "verify"), *report())
