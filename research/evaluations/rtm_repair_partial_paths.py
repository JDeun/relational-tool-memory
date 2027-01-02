"""R6764. Paired uncertainty for partial resets within each library."""

import numpy as np
import rtm_repair_partial_data as src

io, PINS = src.io, src.PINS
DEST = src.file(6764, "paths")
SEED = 676003
REPS = 10_000
LABELS = ("primary", *src.SCENARIOS, "event1", "event2", "event3", "event4")
# Two services for each of 64 primary, 96 full-stream or 16 event requests.
DENOM = np.array([128, *([192] * 5), *([32] * 4)])


def counts(exact, events):
    """Count exact outputs by method, endpoint, family and path."""
    exact, events = np.asarray(exact), np.asarray(events)
    start = np.array([16, 35, 54, 73])
    if (
        exact.shape != (6, 5, 6, 12, 96, 2)
        or exact.dtype.kind != "b"
        or events.shape != (6, 12, 4)
        or events.dtype.kind not in "iu"
        or (events < start).any()
        or (events > start + 3).any()
    ):
        raise ValueError("Expected binary matches and four registered event times")
    time = np.arange(96)
    window = (time >= events[..., None]) & (time < events[..., None] + 16)
    hits = np.einsum("mfpt,fpet->mefp", exact[:, 4].sum(-1), window)
    return np.concatenate(
        (hits.sum(1, keepdims=True), exact.sum((-1, -2)), hits), axis=1
    )


def summarize(exact, events):
    """Use a common draw of whole paths for every method and endpoint."""
    total = counts(exact, events)
    paired = total[:1] - total[1:]
    weight = np.random.default_rng(SEED).multinomial(
        12, np.full(12, 1 / 12), size=(REPS, 6)
    )
    # Sum integer counts before division so exact ties have zero difference.
    draws = weight.reshape(REPS, 72) @ paired.reshape(-1, 72).T
    bounds = np.quantile(draws, [0.025, 0.975], axis=0).reshape(2, 5, len(LABELS))
    return {
        "level": total / DENOM[None, :, None, None],
        "rate": total.sum((-1, -2)) / (72 * DENOM),
        "path": paired / DENOM[None, :, None, None],
        "center": paired.sum((-1, -2)) / (72 * DENOM),
        "interval": bounds / (72 * DENOM),
    }


def report():
    io.load(src.file(6763, "verify"), PINS[6763])
    w = io.load(src.DEST, PINS[6760])
    score = io.load(src.file(6762, "score"), PINS[6762])
    return {
        "run": 6764,
        "registration": src.REG,
        "freeze": PINS[6761],
        "sources": [PINS[n] for n in (6760, 6761, 6762, 6763)],
        "seed": SEED,
        "replicates": REPS,
        "readers": src.READERS,
        "comparisons": src.READERS[1:],
        "endpoints": LABELS,
        "layout": "Level by reader, endpoint, library and path. Rate averages the 72 paths. Path and center are partial minus each comparator. Interval adds a leading lower/upper axis. Primary averages the first 16 requests including each transition in overlap. Five full scenarios precede the four separate overlap windows. Both services count equally.",
    }, summarize(score["exact"], w["events"])


if __name__ == "__main__":
    io.save(DEST, *report())
