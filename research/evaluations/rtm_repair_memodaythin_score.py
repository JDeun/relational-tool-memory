"""R8918. Score internal reliability mixing and its measured serving costs."""

import numpy as np
import rtm_repair_memodaythin_data as data
from rtm_repair_memodayonestate_score import _codes

SEED = 891307
DIGIT, SINGLE, LATE, SOFT, HARD, ERASED, EXTERNAL = range(7)


def _paired(correct):
    """Resample both languages, tasks and all requests as one family."""
    families = correct.reshape(2, 7, 2, 16, 2, 4).sum((2, 4, 5))
    net = families[:, SOFT, None] - families
    draws = np.random.default_rng(SEED).integers(16, size=(4096, 16))
    rates = net[:, :, draws].sum(-1) / 256
    ci = np.moveaxis(np.quantile(rates, (0.025, 0.975), axis=2), 0, -1)
    return net.sum(2) / 256, ci


def _arithmetic(raw):
    labels = np.stack([_codes(row["arithmetic"], (64,)) for row in raw])
    np.testing.assert_array_equal(labels[0], labels[1])
    logits = np.stack([row["mathScores"] for row in raw])
    if (
        logits.shape != (2, 64, 2, 8)
        or logits.dtype.kind != "f"
        or not np.isfinite(logits).all()
    ):
        raise ValueError(
            "Expected complete arithmetic scores for base and internal paths"
        )
    predicted = logits.argmax(-1)
    return (predicted == labels[..., None]).sum(1), (
        predicted[:, :, 0] != predicted[:, :, 1]
    ).sum(1)


def _cost(raw, hits):
    """Only compare energy where both counters and both hit counts are valid."""
    wall = np.stack([row["wallMs"] for row in raw])
    peak = np.stack([row["peakExtra"] for row in raw])
    shape = (2, 7, 64, 4)
    if (
        wall.shape != shape
        or wall.dtype.kind not in "fiu"
        or not np.isfinite(wall).all()
        or (wall <= 0).any()
    ):
        raise ValueError("Expected positive elapsed times for every request")
    if peak.shape != shape or peak.dtype.kind not in "iu" or (peak < 0).any():
        raise ValueError("Expected nonnegative peak allocations in bytes")
    total = wall.sum((2, 3), dtype=np.float64)
    p95 = np.quantile(wall, 0.95, axis=(2, 3), method="linear")
    peak = peak.max((2, 3))
    counters = np.stack([row["mJ"] for row in raw])
    if counters.shape != (2, 7, 8, 2) or counters.dtype.kind not in "iu":
        raise ValueError("Expected eight integer energy readings per path")
    start, end = np.moveaxis(counters, -1, 0)
    available = ((start >= 0) & (end > start)).all(-1) & (hits > 0)
    mj = np.zeros((2, 7), dtype=np.int64)
    mj[available] = (end[available] - start[available]).sum(-1)
    per_hit = np.divide(mj, 1000 * hits, out=np.full((2, 7), -1.0), where=available)

    # Cross-multiply before dividing to preserve exact ties in millijoules.
    def nonworse(k):
        return (
            available[:, SOFT]
            & available[:, k]
            & (hits[:, SOFT] * total[:, k] >= hits[:, k] * total[:, SOFT])
            & (p95[:, SOFT] <= p95[:, k])
            & (peak[:, SOFT] <= peak[:, k])
            & (mj[:, SOFT] * hits[:, k] <= mj[:, k] * hits[:, SOFT])
        )

    efficient = (
        available[:, SOFT]
        & available[:, DIGIT]
        & (hits[:, SOFT] >= hits[:, DIGIT])
        & (10 * hits[:, SOFT] * total[:, DIGIT] >= 11 * hits[:, DIGIT] * total[:, SOFT])
        & (p95[:, SOFT] < p95[:, DIGIT])
        & (mj[:, SOFT] * hits[:, DIGIT] < mj[:, DIGIT] * hits[:, SOFT])
    )
    return (
        {
            "wallMs": total,
            "p95": p95,
            "peak": peak,
            "goodput": 1000 * hits / total,
            "joulesPerCorrect": per_hit,
            "efficient": efficient,
        },
        nonworse(SINGLE) & nonworse(LATE),
        nonworse(EXTERNAL),
    )


def summarize(raw, ep, lock, truth):
    """Return per-model effects. All interventions compare with the timed soft answer."""
    if len(raw) != 2:
        raise ValueError("Expected both backbones")
    choice = _codes(ep["choice"], (64,), 2)
    group = _codes(ep["group"], (64,), 3)
    source = _codes(truth["source"], (64,), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    target = _codes(truth["target"], (64, 4), 2)
    np.testing.assert_array_equal(target, reports[np.arange(64), :, source])
    if not (np.sort(reports @ [2, 1], axis=1) == np.arange(4)).all():
        raise ValueError("Expected all four polarity pairs per policy")
    pred = _codes(lock["pred"], (2, 7, 64, 4), 2)
    interventions = _codes(lock["intervention"], (2, 4, 64, 4), 2)
    correct = pred == target
    hits = correct.sum((2, 3))
    by_group = np.stack(
        [correct[:, :, group == g].sum((2, 3)) for g in range(3)], axis=-1
    )
    changed = (interventions != pred[:, SOFT, None]).sum((2, 3))
    arithmetic_hits, arithmetic_changed = _arithmetic(raw)
    delta, ci = _paired(correct)
    wins = (hits[:, SOFT, None] >= hits + 6) & (ci[..., 0] > 0)
    safety = (changed[:, 2] <= 2) & (changed[:, 3] == 0) & (arithmetic_changed == 0)
    passed = safety & wins[:, HARD] & wins[:, ERASED]
    middle = wins[:, SINGLE] & wins[:, LATE]
    cost, matched, external = _cost(raw, hits)
    strong = passed & middle & matched
    return {
        "hits": hits,
        "byGroup": by_group,
        "sourceHits": np.asarray((choice == source).sum()),
        "changed": changed,
        "arithmeticHits": arithmetic_hits,
        "arithmeticChanged": arithmetic_changed,
        "externalChanged": (pred[:, EXTERNAL] != pred[:, SOFT]).sum((1, 2)),
        "delta": delta,
        "ci": ci,
        "safety": safety,
        "passed": passed,
        "middle": middle,
        "strong": strong,
        "unique": strong & wins[:, EXTERNAL] & external,
        **cost,
    }


def report():
    ep, qwen, gemma, lock = map(data.read, range(8914, 8918))
    return {
        "run": 8918,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8913, 8918)],
        "seed": SEED,
        "layout": (
            "Model by digit direct, single linear, late mixing, internal soft, hard, "
            "erased and external middle mixing. Groups checked, uncertain and stable. "
            "Changed compares observed, own flip, other flip and restored to timed soft. "
            "Arithmetic uses unmodified base before and after the trial. Rate differences subtract each arm "
            "from soft with sixteen paired bilingual task families. Times in ms over all "
            "requests, p95 per request, peak extra bytes, correct/s and device J/correct. "
            "Missing energy or zero correct gives -1."
        ),
    }, summarize([qwen, gemma], ep, lock, data.labels())


if __name__ == "__main__":
    data.io.save(data.file(8918, "score"), *report())
