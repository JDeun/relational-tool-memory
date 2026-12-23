"""R8960. Compare per-question calibration with and without reference setup."""

import numpy as np
import rtm_repair_memodaypairedhint_data as data
from rtm_repair_memodaybudgetexit_score import _binary

SEED = 895502
PLAIN, LATE, PROTOTYPE, INTERNAL, ERASED, SWAPPED, EARLY = range(7)
ACCURACY = [PLAIN, LATE, PROTOTYPE, ERASED, SWAPPED]
DIRECT = [PLAIN, LATE, PROTOTYPE, EARLY]


def _panel(raw, key, shape, *, duration=False):
    x = np.stack([r[key] for r in raw])
    if x.shape != (2, *shape):
        raise ValueError(f"Invalid {key} shape")
    if duration:
        if x.dtype.kind not in "fiu" or not np.isfinite(x).all() or (x <= 0).any():
            raise ValueError(f"Expected positive finite durations for {key}")
    elif x.dtype.kind not in "iu" or (x < 0).any():
        raise ValueError(f"Invalid {key} counter")
    return x


def _energy(raw, key, shape):
    values = _panel(raw, key, (*shape, 2))
    start, end = np.moveaxis(values, -1, 0)
    if (end <= start).any():
        raise ValueError(f"Nonincreasing {key} counter")
    return end - start


def _resources(raw, hits):
    wall = _panel(raw, "wallMs", (7, 64, 4), duration=True)
    peak = _panel(raw, "peakExtra", (7, 64, 4)).max((2, 3))
    mj = _energy(raw, "mJ", (7, 8)).sum(-1)
    total = wall.sum((2, 3), dtype=np.float64)
    setup = _panel(raw, "setupMs", (64,), duration=True).sum(1, dtype=np.float64)
    setup_mj = _energy(raw, "setupMJ", ())
    setup_peak = _panel(raw, "setupPeak", ())
    # Each report-dependent path bears the full preparation cost once, even
    # if a policy's evidence fails the gate. Service p95 is measured separately.
    uses_reports = np.array([False, True, True, True, True, True, False])
    cold_ms = total + setup[:, None] * uses_reports
    cold_mj = mj + setup_mj[:, None] * uses_reports
    cold_peak = np.maximum(peak, setup_peak[:, None] * uses_reports)
    return {
        "wallMs": total,
        "p95": np.quantile(wall, 0.95, axis=(2, 3), method="linear"),
        "peak": peak,
        "goodput": 1000 * hits / total,
        "joulesPerCorrect": mj / (1000 * hits),
        "coldGoodput": 1000 * hits / cold_ms,
        "coldJoulesPerCorrect": cold_mj / (1000 * hits),
        "coldPeak": cold_peak,
    }


def _paired(correct):
    # Each bilingual question retains four requests in each language.
    family = correct.reshape(2, 7, 32, 8).sum(-1)
    diff = family[:, INTERNAL, None] - family
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    samples = diff[:, :, draws].sum(-1)
    bounds = np.quantile(samples, (0.025, 0.975), axis=-1)
    return diff.sum(2), np.moveaxis(bounds, 0, -1)


def summarize(raw, lock, truth):
    if len(raw) != 2:
        raise ValueError("Expected both models")
    pred = _binary(lock["pred"], (2, 7, 64, 4), "predictions")
    target = _binary(truth["target"], (64, 4), "target")
    gate = _binary(np.stack([r["gate"] for r in raw]), (2, 64), "gate")
    correct = pred == target
    hits = correct.sum((2, 3))
    if not hits.all():
        raise ValueError("Zero hits preclude per-correct energy comparisons")
    delta, ci = _paired(correct)
    passed = ((delta[:, ACCURACY] >= 6) & (ci[:, ACCURACY, 0] > 0)).all(1)
    cost = _resources(raw, hits)
    speed = cost["coldGoodput"]
    efficient = passed & (speed[:, INTERNAL, None] > speed[:, DIRECT]).all(1)
    for key in ("coldJoulesPerCorrect", "p95", "coldPeak"):
        x = cost[key]
        efficient &= (x[:, INTERNAL, None] <= x[:, DIRECT]).all(1)
    return {
        "hits": hits,
        "deltaHits": delta,
        "ciHits": ci,
        "gateCount": gate.sum(1),
        "passed": passed,
        "efficient": efficient,
        **cost,
    }


def report():
    qwen, gemma, lock = map(data.read, (8957, 8958, 8959))
    return {
        "run": 8960,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8955, 8960)],
        "seed": SEED,
        "layout": (
            "Model by plain, late, prototype, internal, erased, swapped and early. "
            "Internal minus each path in hits, paired by bilingual question. "
            "Gate counts enabled policies. Wall totals and request p95 in ms, "
            "peak additional bytes, correct per second and device J per correct. "
            "Cold metrics charge all reference setup once to paths 1 through 5 "
            "and use the larger of setup and service peaks."
        ),
    }, summarize([qwen, gemma], lock, data.labels())


if __name__ == "__main__":
    data.io.save(data.file(8960, "score"), *report())
