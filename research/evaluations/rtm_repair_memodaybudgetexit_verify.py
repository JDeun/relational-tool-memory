"""R8947. Recount locked decisions and resource comparisons from GB10 traces."""

from math import fsum

import numpy as np
import rtm_repair_memodaybudgetexit_data as data

SHAPE = (5, 64, 4)
COMPARISONS = ((1, 4), (3, 1), (3, 0), (3, 2), (2, 0))
eq = np.testing.assert_array_equal


def _array(x, shape, kind, name, *, binary=False):
    if x.shape != shape or x.dtype.kind not in kind or not np.isfinite(x).all():
        raise ValueError(f"Invalid {name} panel")
    if (x < 0).any() or (binary and (x > 1).any()):
        raise ValueError(f"Invalid {name} value")


def _energy(records):
    if records.shape != (5, 8, 2) or records.dtype.kind not in "iu":
        raise ValueError("Expected eight integer counter pairs per path")
    totals = []
    for path in records.tolist():
        if not all(0 <= before < after for before, after in path):
            raise ValueError("Missing or nonincreasing GPU energy counter")
        totals.append(sum(after - before for before, after in path))
    return np.array(totals, dtype=np.int64)


def _replay(raw, pred, target):
    _array(raw["early"], SHAPE, "biu", "early", binary=True)
    for key in ("tokens", "peakExtra", "stateBytes"):
        _array(raw[key], SHAPE, "iu", key)
    wall = raw["wallMs"]
    _array(wall, SHAPE, "fiu", "wallMs")
    if not wall.all() or not raw["tokens"].all():
        raise ValueError("Each request needs positive duration and token count")

    hits = np.array([np.count_nonzero(row == target) for row in pred])
    if not hits.all():
        raise ValueError("Zero hits preclude cost comparisons")
    mj = _energy(raw["mJ"])
    # Use exact unrounded raw ms for the stated floating-point thresholds.
    # Cross-check the sums and the two order statistics surrounding p95.
    total = wall.sum(axis=(1, 2), dtype=np.float64)
    p95 = np.percentile(wall, 95, axis=(1, 2), method="linear")
    for k, rows in enumerate(wall):
        values = sorted(rows.ravel().tolist())
        np.testing.assert_allclose(total[k], fsum(values), rtol=1e-12, atol=0)
        # With 256 requests the interpolated order is 0.95 * 255 = 242.25.
        interpolated = (3 * values[242] + values[243]) / 4
        np.testing.assert_allclose(p95[k], interpolated, rtol=1e-12, atol=0)
    peak = np.array([max(x.ravel().tolist()) for x in raw["peakExtra"]])
    tokens = np.array([sum(x.ravel().tolist()) for x in raw["tokens"]])
    exits = np.array([np.count_nonzero(x) for x in raw["early"]])
    goodput = 1000 * hits / total
    joules = mj / (1000 * hits)
    pairs = []
    for arm, base in COMPARISONS:
        gain = hits[arm] - hits[base]
        rate = goodput[arm] / goodput[base]
        energy = joules[arm] / joules[base]
        passed = (
            gain >= -2
            and rate >= 1.05
            and energy <= 0.95
            and p95[arm] <= 1.03 * p95[base]
            and peak[arm] <= 1.01 * peak[base]
        )
        pairs.append((gain, rate, energy, passed))
    delta, rate, energy, passed = map(np.asarray, zip(*pairs, strict=True))
    return {
        "hits": hits,
        "wallMs": total,
        "p95": p95,
        "peak": peak,
        "tokens": tokens,
        "exits": exits,
        "goodput": goodput,
        "joulesPerCorrect": joules,
        "deltaHits": delta,
        "goodputRatio": rate,
        "energyRatio": energy,
        "passed": passed,
    }


def verify(raw, lock, truth, score):
    if len(raw) != 2:
        raise ValueError("Two measured models required")
    pred, target = lock["pred"], truth["target"]
    _array(pred, (2, *SHAPE), "biu", "pred", binary=True)
    _array(target, (64, 4), "biu", "target", binary=True)
    rows = [_replay(r, p, target) for r, p in zip(raw, pred, strict=True)]
    checked = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    if checked.keys() != score.keys():
        raise ValueError("Unverified or missing score field")
    for key, value in checked.items():
        eq(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, atol=1e-12, rtol=1e-12, err_msg=key
            )
        else:
            eq(score[key], value, strict=True, err_msg=key)
    return checked


def report():
    qwen, gemma, lock, score = map(data.read, range(8943, 8947))
    checked = verify([qwen, gemma], lock, data.labels(), score)
    return {
        "run": 8947,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8943, 8947)],
        "layout": (
            "Locked hit counts and resource gates checked per model. Comparisons "
            "are internal single vs dual, internal early vs internal single, "
            "external single and external early, then external early vs external single. "
            "Goodput and energy ratios divide each candidate by its control."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "passed": checked["passed"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8947, "verify"), *report())
