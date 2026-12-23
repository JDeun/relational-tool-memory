"""R8923. Strict break-even counts with measured one-time reader fitting."""

import numpy as np
import rtm_repair_memodaypayoff_data as data
import rtm_repair_memodaythin_data as thin


def crossing(base_hits, base_cost, hits, cost, setup):
    """Prefer strict inequality and exact integer counters at a tie."""
    if min(base_hits, base_cost, hits, cost, setup) <= 0:
        return 0
    advantage = hits * base_cost - base_hits * cost
    return 1 + base_hits * setup // advantage if advantage > 0 else -1


def increment(pair):
    if pair.shape[-1] != 2 or pair.dtype.kind not in "iu":
        raise ValueError("Invalid GPU counter")
    if (pair[..., 0] < 0).any() or (pair[..., 0] >= pair[..., 1]).any():
        return -1
    return sum(int(b) - int(a) for a, b in pair.reshape(-1, 2))


def panel(row, hits):
    if (
        hits.shape != (7,)
        or hits.dtype.kind not in "iu"
        or (hits > 256).any()
        or (hits < 0).any()
    ):
        raise ValueError("Invalid correct counts")
    ms = row["wallMs"]
    training = float(row["trainingMs"])
    if (
        ms.shape != (7, 64, 4)
        or not np.isfinite(ms).all()
        or ms.min() <= 0
        or not np.isfinite(training)
        or training <= 0
    ):
        raise ValueError("Invalid durations")
    ns = np.rint(ms * 1e6).astype(np.int64).sum((1, 2)).tolist()
    fit = round(training * 1e6)
    if min(*ns, fit) <= 0:
        raise ValueError("Expected at least one ns")
    train_mj = increment(row["trainingMJ"])
    mj = [increment(x) for x in row["mJ"]]
    hits = hits.tolist()
    result = np.array(
        [
            [
                crossing(hits[0], ns[0], hits[k], ns[k], fit),
                crossing(hits[0], mj[0], hits[k], mj[k], train_mj),
            ]
            for k in range(1, 7)
        ]
    )
    joint = result.max(1)
    joint[np.any(result == -1, axis=1)] = -1
    joint[np.any(result == 0, axis=1)] = 0
    throughput = np.empty((7, 2))
    joules = np.full((7, 2), -1.0, dtype=float)
    peak = row["peakExtra"].max((1, 2))
    peak[1:] = np.maximum(peak[1:], int(row["trainingPeak"]))
    for k, count in enumerate(hits):
        for col, batches in enumerate((1, 4)):
            throughput[k, col] = (1e9 * batches * count) / (
                batches * ns[k] + (fit if k else 0)
            )
            if mj[k] > 0 and (not k or train_mj > 0) and count:
                joules[k, col] = (batches * mj[k] + (train_mj if k else 0)) / (
                    1000 * batches * count
                )
    return {
        "crossing": result,
        "joint": joint,
        "goodput": throughput,
        "perHit": joules,
        "peak": peak,
        "passed": 0 < joint[2] <= 4 and hits[3] >= hits[0],
    }


def report():
    hits = thin.read(8918)["hits"]
    rows = [panel(thin.read(i + 8915), h) for i, h in enumerate(hits)]
    return {
        "run": 8923,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8915, 8916, 8918)],
        "layout": "Crossing by model, methods 1 through 6, time then energy in 256-request batches. Joint requires both. Zero for unavailable and -1 for no strict improvement. Throughput and J/hit by all seven methods at one and four batches, energy -1 if unavailable. Peak uses larger of separate stages. Passed uses internal soft.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8923, "score"), *report())
