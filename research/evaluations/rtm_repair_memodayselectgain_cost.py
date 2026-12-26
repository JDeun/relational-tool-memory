"""R9596. Matched timing with and without a cached neutral prefix."""

import numpy as np
from rtm_repair_memodayearlygate_cost import targets

# Different implementations of one decision rule share its sealed response.
PROFILE = (0, 1, 12, 3, 4, 5, 6, 7, 0, 4, 10, 14)
DIRECT = [3, 4, 5, 6, 7, 11]


def schedule(old, prob):
    """First independent stale DP history, split between the two twins."""
    if (
        old.shape != (32,)
        or prob.shape != (2, 32)
        or not np.isin(old, (-1, 1)).all()
        or not ((prob >= 0) & (prob <= 1)).all()
    ):
        raise ValueError("Expected two valid source posteriors for each address")
    site = np.arange(32)
    flip = prob[site // 16, site]
    tick = 4 + 4 * old * np.sign(0.5 - flip)
    rng = np.random.default_rng(958701)
    return {
        "tick": tick.astype(np.uint8),
        "order": np.stack([rng.permutation(12) for _ in site]),
    }


def compare(raw, plan, reference, answers, hooks, superior):
    scores, ns, base = raw["scores"], raw["ns"], raw["base"]
    lengths = raw["lengths"]
    tick, order = plan["tick"], plan["order"]
    if (
        scores.shape != (32, 12, 16)
        or scores.dtype != np.float32
        or ns.shape != (32, 12, 3)
        or base.shape != (32, 12)
        or ns.dtype.kind != "i"
        or base.dtype.kind != "i"
        or min(ns.min(), base.min()) <= 0
        or lengths.shape != (16, 2)
        or lengths.dtype.kind not in "iu"
        or lengths.min() <= 0
        or (lengths[:, 0] > lengths[:, 1]).any()
        or tick.shape != (32,)
        or tick.dtype.kind not in "iu"
        or not np.isin(tick, (0, 4, 8)).all()
        or order.shape != (32, 12)
        or order.dtype.kind not in "iu"
        or not (np.sort(order, axis=1) == np.arange(12)).all()
        or reference.shape != (26, 3, 16, 16)
        or answers.shape != (32, 16)
        or not np.isfinite(reference).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid sample, execution order or scores")
    ctx = np.arange(32) % 16
    ref = reference[np.array(PROFILE)[None, :], tick[:, None] // 4, ctx[:, None]]
    errors = np.max(np.abs(scores.astype(float) - ref), axis=(0, 2))
    flips = ((scores > 0) != (ref > 0)).sum((0, 2))
    valid = (
        hooks
        and all(np.array_equal(raw[k], plan[k]) for k in ("tick", "order"))
        and np.array_equal(raw["timedLengths"], lengths[ctx])
        and (errors <= 1e-4).all()
        and not flips.any()
    )
    hits = ((scores > 0) == answers[:, None, :]).sum((0, 2))
    wall, cpu, peak = np.moveaxis(ns, 2, 0)
    elapsed = wall.sum(0)
    extra = peak.max(0)
    # Cross-multiply exact integer counts. Cached paths are diagnostics only.
    wins = np.array(
        [
            valid
            and extra[0] <= extra[j]
            and 10 * int(hits[0]) * int(elapsed[j])
            >= 11 * int(hits[j]) * int(elapsed[0])
            for j in DIRECT
        ],
        dtype=bool,
    )
    return {
        "hits": hits,
        "scoreError": errors,
        "flips": flips,
        "wallMs": elapsed / 1e6,
        "cpuMs": cpu.sum(0) / 1e6,
        "medianMs": np.median(wall, axis=0) / 1e6,
        "p95Ms": np.quantile(wall, 0.95, axis=0) / 1e6,
        "peakBytes": extra,
        "totalBytes": (base + peak).max(0),
        "rate": 1e9 * hits / elapsed,
        "cacheSpeedup": elapsed[[0, 4]] / elapsed[[8, 9]],
        "valid": np.asarray(valid),
        "wins": wins,
        "efficient": np.asarray(superior and wins.all()),
    }


def report():
    import rtm_repair_memodayselectgain_data as m

    bank = m.read(9587)
    answers = targets(m.read(9586)["index"], bank["truth"][0])
    plan = schedule(bank["old"][0], bank["prob"][0, 0, :, 1, 4])
    scores, gates = m.read(9593)["scores"], m.read(9595)
    models = [
        compare(
            m.read(9591 + i),
            plan,
            scores[i],
            answers,
            gates["hooks"][i],
            gates["superior"][i],
        )
        for i in range(2)
    ]
    return {
        "run": 9596,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9586, 9587, 9591, 9592, 9593, 9595)],
        "arms": m.TIMED,
        "profiles": PROFILE,
        "comparators": DIRECT,
        "seed": 958701,
        "layout": "Model by timed path. 32 batches of 16 decisions. Total wall and CPU ms, median and p95 batch ms, peak additional and total allocated bytes, hits per second. cacheSpeedup is uncached/cached elapsed time for selective internal and direct Z. Wins require path 0 to deliver 10% more hits per second with no extra peak increase versus each comparator. Efficiency also requires R9595 superiority.",
    }, {k: np.stack([row[k] for row in models]) for k in models[0]}


if __name__ == "__main__":
    import rtm_repair_memodayselectgain_data as m

    m.io.save(m.file(9596, "cost"), *report())
