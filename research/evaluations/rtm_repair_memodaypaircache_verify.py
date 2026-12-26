"""R9250. Replay relationship updates and independently audit score-cache cost."""

import numpy as np
import rtm_repair_memodaypaircache_measure as m
from rtm_repair_memodayonly_verify import _join
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal
PHASES = [0, 0, 1, 2]
READERS = [0, 1, 3, 4]


def _inputs(raw):
    shape = (24, 4, 2, 4)
    for key, size, dtype in (
        ("wall", shape, np.int64),
        ("cpu", shape, np.int64),
        ("scores", (*shape, 2, 64, 4), np.float64),
        ("relation", (*shape, 2, 64), np.int8),
        ("bytes", (4, 2), np.int64),
    ):
        if raw[key].shape != size or raw[key].dtype != dtype:
            raise ValueError(f"Invalid {key} record")
    if not np.isfinite(raw["scores"]).all() or (raw["bytes"] < 0).any():
        raise ValueError("Invalid scores or storage sizes")
    for clock in ("wall", "cpu"):
        if (raw[clock] <= 0).any():
            raise ValueError(f"Missing {clock} durations")
    rng = np.random.default_rng(924801)
    order = raw["order"]
    if order.dtype.kind not in "iu" or order.shape != (24, 8):
        raise ValueError("Expected all eight timed paths per repetition")
    eq(order, np.stack([rng.permutation(8) for _ in range(24)]))
    # Common inputs are float32, as are the stored signs. Both edges are int64.
    for key in ("shared", "evidence"):
        if raw[key].shape != () or raw[key].dtype.kind not in "iu":
            raise ValueError(f"Invalid {key} byte count")
    eq(raw["shared"], 3 * 64 * 4 * 1024 * 4)
    eq(raw["evidence"], 2 * 64 * (2 * 8 + 2 * 2 * 8 + 4))


def _accuracy(bank, policy, prior, labels, raw):
    signs = _join(bank)
    eq(policy["direction"], signs)
    eq(policy["pred"], policy["scores"] > 0)
    eq(policy["scores"][0], policy["scores"][2])
    # Changing the evidence must not change the grading labels.
    use_b = (signs[0] < 0).astype(int)
    truth = labels[np.arange(64)[None, :, None], np.arange(4), use_b[..., None]]
    hits = np.empty((4, 4), dtype=np.int64)
    error = np.empty((4, 2))
    mismatch = np.empty((4, 2), dtype=np.int64)
    valid = np.empty((4, 2), dtype=bool)
    for i, reader in enumerate(READERS):
        ref = policy["scores"][PHASES, reader]
        pred = policy["pred"][PHASES, reader]
        hits[i] = (pred == truth).sum(axis=(1, 2, 3))
        eq(hits[i], prior["hits"][PHASES, reader])
        for cache in (0, 1):
            actual = raw["scores"][:, i, cache]
            error[i, cache] = np.abs(actual - ref).max()
            mismatch[i, cache] = np.count_nonzero((actual > 0) != pred)
            relation = raw["relation"][:, i, cache]
            valid[i, cache] = (
                error[i, cache] <= 1e-4
                and mismatch[i, cache] == 0
                and (relation == signs[PHASES]).all()
                and np.array_equal(actual[:, 0], actual[:, -1])
                and raw["bytes"][i, cache] == cache * ref[0].nbytes
            )
    return {"hits": hits, "maxError": error, "mismatch": mismatch, "valid": valid}


def _ci(samples):
    ordered = np.sort(samples, axis=0)
    return np.stack([_percentile(ordered, q, 40) for q in (1, 39)], axis=-1)


def _cost(raw, hits, valid):
    wall = raw["wall"]
    # Preserve the four-stage cycle and all alternatives for each resampled run.
    clocks = np.stack((wall[..., -1], wall.sum(-1)), axis=-1)
    totals = clocks.sum(0)
    direct, cached = totals[:, 0], totals[:, 1]
    saved = direct - cached
    draws = np.random.default_rng(924901).integers(24, size=(4096, 24))
    freq = np.stack([np.bincount(row, minlength=24) for row in draws])
    pooled = (freq @ clocks.reshape(24, -1)).reshape(-1, 4, 2, 2)
    ci = _ci((pooled[:, :, 0] - pooled[:, :, 1]) / pooled[:, :, 0])
    faster = valid.all(1)[:, None] & (10 * saved >= direct) & (ci[..., 0] > 0)
    correct = hits.sum(-1)
    good = 24e9 * correct[:, None] / totals[..., 1]
    relative = good[0, 1] / good[2:, 1] - 1
    # Every run uses the same questions, so only cycle duration varies.
    durations = pooled[:, :, 1, 1].astype(float)
    rel_ci = _ci((correct[0] * durations[:, 2:]) / (correct[2:] * durations[:, :1]) - 1)
    wins = valid.all() & (relative > 0).all() & (rel_ci[:, 0] > 0).all()
    return {
        "wallMs": wall.sum(0) / 24e6,
        "cpuMs": raw["cpu"].sum(0) / 24e6,
        "p95Ms": _percentile(np.sort(wall, axis=0), 19, 20) / 1e6,
        "totalMs": totals[..., 1] / 24e6,
        "good": good,
        "saving": saved / direct,
        "ci": ci,
        "faster": faster,
        "relative": relative,
        "relCI": rel_ci,
        "wins": np.asarray(wins),
    }


def check(bank, policy, prior, labels, raw, score):
    _inputs(raw)
    expected = _accuracy(bank, policy, prior, labels, raw)
    expected.update(_cost(raw, expected["hits"], expected["valid"]))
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
    return {
        "reproduced": np.asarray(True),
        "faster": expected["faster"],
        "wins": expected["wins"],
    }


def report():
    return {
        "run": 9250,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9237, 9239, 9240, 9248, 9249)],
        "layout": "Verified joined sources, decisions, restoration, memory sizes, timings and paired correction and full-cycle intervals for all eight paths.",
    }, check(
        m.only.read(9237),
        m.only.read(9239),
        m.only.read(9240),
        m.only.pairing()[1],
        m.read(9248),
        m.read(9249),
    )


if __name__ == "__main__":
    m.io.save(m.file(9250, "verify"), *report())
