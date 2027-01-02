"""R6787. Compare trust handoffs on repeated and alternating tasks."""

import numpy as np
import rtm_repair_handoff_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6787, "decision")
SEED = 678325
REPS = 10_000
GROUPS = ("repeat", "alternate")
COMPARISONS = ("half-carry", "half-reset", "half-fixed", "carry-reset")
PER_ORDER = 3 * 96 * 2
PER_GROUP = 2 * PER_ORDER


def summarize(exact):
    """Resample matched paths within each library, keeping both orders together."""
    exact = np.asarray(exact)
    if exact.shape != (2, 4, 4, 4, 6, 12, 96, 2) or exact.dtype.kind != "b":
        raise ValueError("Expected service matches for both panels and all four tasks")
    # Episode 1 only establishes trust. Both services in episodes 2-4 count.
    order = exact[:, :, :, 1:].sum(axis=(3, 6, 7))
    total = order.reshape(2, 4, 2, 2, 6, 12).sum(axis=3)
    delta = total[:, [0, 0, 0, 1]] - total[:, [1, 2, 3, 2]]
    rng = np.random.default_rng(SEED)
    intervals = []
    for panel in delta:
        weights = rng.multinomial(12, np.full(12, 1 / 12), size=(REPS, 6))
        # Use the same sampled paths for every paired difference and group.
        draws = weights.reshape(REPS, 72) @ panel.reshape(-1, 72).T
        bounds = np.quantile(draws, [0.025, 0.975], axis=0)
        intervals.append(bounds.reshape(2, 4, 2))
    n = 72 * PER_GROUP
    return {
        "orderRate": order.sum((-1, -2)) / (72 * PER_ORDER),
        "level": total / PER_GROUP,
        "rate": total.sum((-1, -2)) / n,
        "path": delta / PER_GROUP,
        "center": delta.sum((-1, -2)) / n,
        "interval": np.stack(intervals, axis=1) / n,
    }


def decide(center, interval, restored):
    """Require both primary gains, both guardrails and all restorations per panel."""
    center, interval, restored = map(np.asarray, (center, interval, restored))
    if (
        center.shape != (2, 4, 2)
        or interval.shape != (2, *center.shape)
        or not np.isfinite(center).all()
        or not np.isfinite(interval).all()
        or (np.abs(center) > 1).any()
        or (np.abs(interval) > 1).any()
        or (interval[0] > interval[1]).any()
        or restored.shape != (2, 4)
        or restored.dtype.kind != "b"
    ):
        raise ValueError("Invalid handoff differences, intervals or restoration flags")
    # Repeated tasks use reset as primary control, alternating tasks use carry.
    primary = center[:, [1, 0], [0, 1]]
    primary_interval = interval[:, :, [1, 0], [0, 1]]
    guard = center[:, [0, 1], [0, 1]]
    gain = primary >= [0.002, 0.005]
    positive = primary_interval[0] > 0
    protect = guard >= -0.005
    panel = (gain & positive & protect).all(1) & restored.all(1)
    carry = center[:, 3]
    return {
        "primary": primary,
        "primaryInterval": primary_interval,
        "guard": guard,
        "gain": gain,
        "positive": positive,
        "protect": protect,
        "restored": restored,
        "panel": panel,
        "passed": np.asarray(panel.all()),
        "predictions": np.stack(
            (carry[:, 1] < 0, carry[:, 0] > 0, ~gain[:, 0]), axis=1
        ),
    }


def report():
    io.load(src.file(6786, "verify"), PINS[6786])
    frozen = io.load(src.file(6784, "predict"), PINS[6784])
    score = io.load(src.file(6785, "score"), PINS[6785])
    out = summarize(score["exact"])
    out.update(decide(out["center"], out["interval"], frozen["restored"]))
    return {
        "run": 6787,
        "registration": REG,
        "freeze": PINS[6784],
        "sources": [PINS[n] for n in (6784, 6785, 6786)],
        "seed": SEED,
        "replicates": REPS,
        "readers": src.READERS,
        "orders": src.ORDERS,
        "groups": GROUPS,
        "comparisons": COMPARISONS,
        "layout": (
            "OrderRate averages both services over tasks 2-4 by panel, reader and order. "
            "Rate pairs orders into repeated and alternating tasks. Center replaces reader "
            "with comparison. Level and path retain library and path after rate and center "
            "axes. Interval prepends a lower and upper percentile axis to center. "
            "Primary compares half to reset on repeat and to carry on alternate. Each "
            "panel requires gains >= 0.002 and 0.005 respectively, positive lower bounds, "
            "losses <= 0.005 versus the other control and restoration in all orders. "
            "Predictions by panel test carry below reset on alternate, carry above reset "
            "on repeat, and half gaining less than 0.002 over reset on repeat. "
            "This measures direct computation across task boundaries."
        ),
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
