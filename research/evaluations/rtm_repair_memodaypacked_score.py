"""R9012. Compare batched reference setup, cumulative service and placement."""

import numpy as np
import rtm_repair_memodaypacked_data as data
from rtm_repair_memodayaxis_score import _preservation
from rtm_repair_memodaybudgetexit_score import _binary
from rtm_repair_memodaypairedhint_score import _energy, _panel

SEED = 900707
PLAIN, INTERNAL, LATE = 0, 1, 2
OTHERS = [0, 2, 3, 4, 5]
TRACE = (6, 4, 64, 4)


def _paired(correct):
    # Every cluster keeps all four source worlds and all reports for eight policies.
    counts = correct.reshape(2, 6, 4, 8, 8, 4).sum((2, 4, 5))
    internal = counts[:, INTERNAL, None] - counts
    late = counts[:, LATE] - counts[:, PLAIN]
    gains = np.concatenate((internal, late[:, None]), axis=1)
    draws = np.random.default_rng(SEED).integers(8, size=(4096, 8))
    samples = gains[:, :, draws].sum(-1)
    ci = np.moveaxis(np.quantile(samples, (0.025, 0.975), axis=-1), 0, -1)
    return {
        "delta": internal.sum(2),
        "ci": ci[:, :6],
        "lateDelta": late.sum(1),
        "lateCI": ci[:, 6],
    }


def _resources(raw, hits):
    setup = _panel(raw, "setupMs", (2, 5), duration=True)
    setup_peak = _panel(raw, "setupPeak", (2, 5))
    setup_energy = _energy(raw, "setupMJ", (2, 5))
    gate = np.stack([r["gate"] for r in raw])
    if gate.shape != (2, 2, 5, 64) or gate.dtype != np.bool_:
        raise ValueError("Expected boolean gates per preparation, repeat and policy")
    median = np.median(setup, axis=-1)
    diff = (gate[:, 0, 0] != gate[:, 1, 0]).sum(-1)
    if (
        not _panel(raw, "setupTokens", (2, 5)).all()
        or not _panel(raw, "tokens", TRACE).all()
    ):
        raise ValueError("Expected positive token counts")
    _binary(np.stack([r["early"] for r in raw]), (2, *TRACE), "early exits")
    wall = _panel(raw, "wallMs", TRACE, duration=True)
    peak = _panel(raw, "peakExtra", TRACE).max((2, 3, 4))
    intervals = _energy(raw, "mJ", (6, 32)).reshape(2, 6, 4, 8)
    energy = intervals.sum(-1, dtype=np.float64).cumsum(-1)
    elapsed = wall.sum((3, 4), dtype=np.float64).cumsum(-1)
    # At every prefix each reference path has paid exactly one preparation,
    # using the first 16-row run that produced the fixed memory.
    paths = [1, 2, 3, 5]
    elapsed[:, paths] += setup[:, 1, 0, None, None]
    energy[:, paths] += setup_energy[:, 1, 0, None, None]
    peak[:, paths] = np.maximum(peak[:, paths], setup_peak[:, 1, 0, None])
    return {
        "setupMedian": median,
        "gateDiff": diff,
        "packed": (2 * median[:, 1] <= median[:, 0]) & (diff <= 2),
        "wallMs": elapsed,
        "goodput": 1000 * hits / elapsed,
        "joulesPerCorrect": energy / (1000 * hits),
        "p95": np.quantile(wall, 0.95, axis=(2, 3, 4), method="linear"),
        "peak": peak,
    }


def summarize(raw, lock, target):
    if len(raw) != 2:
        raise ValueError("Expected both measured backbones")
    pred = _binary(lock["pred"], (2, *TRACE), "predictions")
    target = _binary(target, (4, 64, 4), "target")
    own = lock["ownChanges"]
    if (
        own.shape != (2,)
        or own.dtype.kind not in "iu"
        or (own < 0).any()
        or (own > 64).any()
    ):
        raise ValueError("Invalid number of own-address changes")
    correct = pred == target
    hits = correct.sum((3, 4)).cumsum(-1)
    if not hits.all():
        raise ValueError("Undefined energy per correct answer at a measured prefix")
    cost = _resources(raw, hits)
    general = _preservation(raw)
    paired = _paired(correct)
    speed = cost["goodput"][:, :, -1]
    late_pass = (
        (paired["lateDelta"] >= 8)
        & (paired["lateCI"][:, 0] > 0)
        & (speed[:, LATE] > speed[:, PLAIN])
    )
    wins = (
        (paired["delta"][:, OTHERS] >= 8)
        & (paired["ci"][:, OTHERS, 0] > 0)
        & (speed[:, INTERNAL, None] > speed[:, OTHERS])
    )
    better = wins.all(1) & general["preserved"] & (own > 0)
    efficient = better.copy()
    for metric in (cost["p95"], cost["peak"], cost["joulesPerCorrect"][:, :, -1]):
        efficient &= (metric[:, INTERNAL, None] <= metric[:, OTHERS]).all(1)
    return {
        "hits": hits,
        **cost,
        **paired,
        **general,
        "latePass": late_pass,
        "better": better,
        "efficient": efficient,
    }


def report():
    seeds = data.read(9007)["seeds"]
    raw = [data.read(n) for n in (9009, 9010)]
    lock = data.read(9011)
    return {
        "run": 9012,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9007, 9009, 9010, 9011)],
        "seed": SEED,
        "arms": data.ARMS,
        "layout": (
            "Setup medians for 2 and 16 rows. Gate difference uses the first runs. "
            "Cumulative 256-request prefixes charge the first 16-row setup once "
            "to paths 1, 2, 3 and 5. Wall ms, correct/s, GPU J per correct, full "
            "request p95 ms without setup, peak extra bytes including setup. "
            "Full hit deltas compare internal with each method and late with plain. "
            "Eight groups are resampled together across source worlds."
        ),
    }, summarize(raw, lock, data.labels(seeds))


if __name__ == "__main__":
    data.io.save(data.file(9012, "score"), *report())
