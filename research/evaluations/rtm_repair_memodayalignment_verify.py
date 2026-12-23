"""R8979. Replay source and answer comparisons, plus the one timed world."""

import numpy as np
import rtm_repair_memodayalignment_data as data
from rtm_repair_memodaymigration_verify import _check

PANEL = (2, 3, 128, 6, 64)
ALIGNED = 2
MIXED = 1


def _effects(hits, draws):
    """Keep every source and answer comparison paired on the same worlds."""
    difference = hits[..., ALIGNED, None] - hits
    delta = difference.sum(axis=2) / 128
    ci = np.empty((*delta.shape, 2))
    for model, regime, arm in np.ndindex(delta.shape):
        d = difference[model, regime, :, arm]
        totals = np.sort(d[draws].sum(axis=1))
        for bound, tail in enumerate((1, 39)):
            i, r = divmod((len(draws) - 1) * tail, 40)
            ci[model, regime, arm, bound] = (
                (40 - r) * totals[i] + r * totals[i + 1]
            ) / (40 * 128)
    return delta, ci


def _timing(raw, timed_hits):
    if len(raw) != 2 or np.any(timed_hits == 0):
        raise ValueError("Both models and nonzero timed hits required")
    elapsed = np.empty((2, 6))
    p95 = np.empty_like(elapsed)
    peak = np.empty((2, 6), dtype=np.int64)
    joules = np.empty_like(elapsed)
    for m, row in enumerate(raw):
        wall, extra, energy = (row[k] for k in ("wallMs", "peakExtra", "mJ"))
        if (
            wall.shape != (6, 64, 4)
            or wall.dtype.kind not in "iuf"
            or not np.isfinite(wall).all()
            or (wall <= 0).any()
        ):
            raise ValueError("Invalid wallMs")
        if (
            extra.shape != wall.shape
            or extra.dtype.kind not in "iu"
            or (extra < 0).any()
        ):
            raise ValueError("Invalid peakExtra")
        if energy.shape != (6, 8, 2) or energy.dtype.kind not in "iu":
            raise ValueError("Invalid mJ counter pairs")
        for k, intervals in enumerate(energy.tolist()):
            if not all(0 <= start < end for start, end in intervals):
                raise ValueError("Missing or nonincreasing mJ counters")
            mj = sum(end - start for start, end in intervals)
            joules[m, k] = mj / (1000 * timed_hits[m, k])
            elapsed[m, k] = wall[k].sum(dtype=np.float64)
            ordered = sorted(wall[k].ravel().tolist())
            # For 256 requests the 95th percentile is at zero-based rank 242.25.
            p95[m, k] = ordered[242] + 0.25 * (ordered[243] - ordered[242])
            peak[m, k] = extra[k].max()
    return {
        "timedHits": timed_hits,
        "wallMs": elapsed,
        "p95": p95,
        "peak": peak,
        "goodput": 1000 * timed_hits / elapsed,
        "joulesPerCorrect": joules,
    }


def verify(raw, lock, truth, score):
    choice, pred = lock["choice"], lock["pred"]
    source, target = truth["source"], truth["target"]
    _check(choice, PANEL, "biu", 1, "choice")
    _check(pred, (*PANEL, 4), "biu", 1, "pred")
    _check(source, (3, 128, 64), "biu", 1, "source")
    _check(target, (3, 128, 64, 4), "biu", 1, "target")
    sources = 64 - np.count_nonzero(choice != source[:, :, None], axis=-1)
    hits = 256 - np.count_nonzero(pred != target[:, :, None], axis=(-1, -2))
    draws = np.random.default_rng(897305).integers(128, size=(4096, 128))
    delta_source, ci_source = _effects(sources, draws)
    delta, ci = _effects(hits, draws)
    wins = (
        (delta_source >= 0.5)
        & (ci_source[..., 0] > 0)
        & (delta >= 1)
        & (ci[..., 0] > 0)
    )
    passed = wins[..., 0] & wins[..., 1]
    strong = passed & wins[..., 3] & wins[..., 4]
    timing = _timing(raw, hits[:, MIXED, 0])
    efficient = strong[:, MIXED].copy()
    for k in (3, 4):
        efficient &= timing["goodput"][:, ALIGNED] > timing["goodput"][:, k]
        for metric in ("p95", "peak", "joulesPerCorrect"):
            efficient &= timing[metric][:, ALIGNED] <= timing[metric][:, k]
    checked = {
        "sourceHits": sources,
        "hits": hits,
        "meanSource": sources.sum(axis=2) / 128,
        "meanHits": hits.sum(axis=2) / 128,
        "deltaSource": delta_source,
        "delta": delta,
        "ciSource": ci_source,
        "ci": ci,
        "passed": passed,
        "strong": strong,
        "efficient": efficient,
        **timing,
    }
    if checked.keys() != score.keys():
        raise ValueError("Missing or unknown R8978 field")
    for key, value in checked.items():
        np.testing.assert_equal(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(score[key], value, strict=True, err_msg=key)
    return checked


def report():
    obs = data.read(8973)
    qwen, gemma, lock, score = map(data.read, range(8975, 8979))
    checked = verify([qwen, gemma], lock, data.labels(obs["seeds"]), score)
    return {
        "run": 8979,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8948, 8973, 8975, 8976, 8977, 8978)],
        "layout": (
            "Source and answer counts by backbone and regime, with paired world "
            "intervals. Efficiency uses only the first mixed world and the two "
            "direct controls, counting report inference only."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "passed": checked["passed"],
        "strong": checked["strong"],
        "efficient": checked["efficient"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8979, "verify"), *report())
