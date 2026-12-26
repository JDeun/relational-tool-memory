"""R8911. Paired first-build and reuse costs from the five-path valve study."""

import numpy as np
import rtm_repair_memodayreusecost_data as data
import rtm_repair_memodayvalve_data as valve
from rtm_repair_memodayonestate_score import _codes

SEED = 891101
PATHS = [2, 0]


def _break_even(first, later):
    """First durable nonpositive cumulative gap from 64 and 192 summed ns gaps."""
    if later > 0 or (later == 0 and first > 0):
        return -1
    if first <= 0:
        return 1
    # The later mean divides by three times as many requests. Keep exact ties.
    return 1 + (3 * first + (-later) - 1) // (-later)


def _panel(raw, target, index):
    wall = raw["wallMs"]
    if wall.shape != (5, 64, 4) or wall.dtype.kind not in "fiu":
        raise ValueError("Expected durations for five paths and four requests")
    # The experiment converted integer perf_counter_ns differences to ms.
    elapsed = np.rint(wall[PATHS].astype(np.float64, copy=False) * 1e6)
    if not np.isfinite(elapsed).all() or (elapsed <= 0).any():
        raise ValueError("Expected finite positive nanosecond durations")
    ns = elapsed.astype(np.int64).reshape(2, 8, 8, 4)
    pred = _codes(raw["timedPred"], (5, 64, 4), 2)[PATHS]
    correct = (pred == target).reshape(2, 8, 8, 4)
    counters = raw["mJ"]
    if counters.shape != (5, 8, 2) or counters.dtype.kind not in "iu":
        raise ValueError("Expected integer energy counters for eight blocks")
    begin, end = np.moveaxis(counters[PATHS], -1, 0)
    metered = ((begin >= 0) & (end > begin)).all()

    def totals(blocks):
        # Row zero is the full panel. Later rows keep the two paths paired.
        return blocks[:, index].sum(-1)

    first = totals(ns[..., 0].sum(-1))
    later = totals(ns[..., 1:].sum((2, 3)))
    hits = totals(correct.sum((2, 3)))
    first_gap, later_gap = first[0] - first[1], later[0] - later[1]
    goodput = 1e9 * hits / (first + later)
    effects = np.zeros((4, len(index)))
    effects[0] = first_gap / (64 * 1e6)
    effects[1] = later_gap / (192 * 1e6)
    effects[2] = goodput[0] - goodput[1]
    extra_j = 0.0
    valid = np.ones(4, dtype=bool)
    valid[3] = metered and (hits > 0).all()
    if metered:
        mj = totals((end - begin).astype(np.int64))
        extra_j = (mj[0, 0] - mj[1, 0]) / 1000
        if valid[3]:
            per_correct = mj / (1000 * hits)
            effects[3] = per_correct[0] - per_correct[1]

    ci = np.quantile(effects[:, 1:], (0.025, 0.975), axis=1).T
    first_ns, later_ns = int(first_gap[0]), int(later_gap[0])
    crossing = _break_even(first_ns, later_ns)
    extra_ms = (first_ns + later_ns) / 1e6
    return {
        "delta": effects[:, 0],
        "ci": ci,
        "valid": valid,
        "extra": np.array([extra_ms, extra_j]),
        "breakEven": crossing,
        "faster": ci[1, 1] < 0 and 1 <= crossing <= 4 and extra_ms < 0,
        "efficient": valid[2:].all() and ci[2, 0] > 0 and ci[3, 1] <= 0,
    }


def summarize(raw, target):
    _codes(target, (64, 4), 2)
    if len(raw) != 2:
        raise ValueError("Expected both backbones")
    draws = np.random.default_rng(SEED).integers(8, size=(4096, 8))
    index = np.vstack((np.arange(8), draws))
    rows = [_panel(row, target, index) for row in raw]
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def report():
    raw = [valve.read(n) for n in (8896, 8897)]
    target = valve.read(8899)["target"]
    return {
        "run": 8911,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8896, 8897, 8899)],
        "seed": SEED,
        "layout": (
            "Filtered internal minus direct by model. Effects are mean first ms, "
            "mean later ms, correct/s and device J/correct. Paired 95% intervals "
            "resample eight timing blocks. Invalid effects are zeroed. Extra totals "
            "are ms and device J, with zero for missing energy. Break-even assumes "
            "constant later cost, -1 if none and extrapolated beyond four requests."
        ),
    }, summarize(raw, target)


if __name__ == "__main__":
    data.io.save(data.file(8911, "score"), *report())
