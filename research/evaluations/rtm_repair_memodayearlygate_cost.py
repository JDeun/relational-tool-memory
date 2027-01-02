"""R9526. Seven live score paths including the prior two-pass selector."""

import numpy as np
from rtm_repair_memodayfocuspair_data import labels


def targets(index, truth):
    site = np.arange(32)
    side = (truth[site // 16, site] < 0).astype(int)
    return labels(index).reshape(16, 16, 2)[site % 16, :, side]


def compare(raw, plan, reference, answers, hooks, maintained, superior):
    scores = raw["scores"]
    ns, base = raw["ns"], raw["base"]
    lengths = raw["lengths"]
    if (
        scores.shape != (32, 7, 16)
        or scores.dtype != np.float32
        or ns.shape != (32, 7, 3)
        or base.shape != (32, 7)
        or ns.dtype.kind != "i"
        or base.dtype.kind != "i"
        or lengths.shape != (16, 2)
        or lengths.min() <= 0
        or (lengths[:, 0] > lengths[:, 1]).any()
        or min(ns.min(), base.min()) <= 0
        or not np.isfinite(scores).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Invalid path timing, allocation, lengths or scores")
    context = np.arange(32) % 16
    expected = np.stack([ref[plan["tick"], context] for ref in reference[:7]], axis=1)
    error = np.abs(scores - expected).max((0, 2))
    flips = ((scores > 0) != (expected > 0)).sum((0, 2))
    valid = (
        hooks
        and all(np.array_equal(raw[k], plan[k]) for k in ("tick", "order"))
        and np.array_equal(raw["timedLengths"], lengths[context])
        and (error <= 1e-4).all()
        and not flips.any()
    )
    hits = ((scores > 0) == answers[:, None, :]).sum((0, 2))
    wall, cpu, peak = np.moveaxis(ns, 2, 0)
    total = wall.sum(0)
    extra = peak.max(0)
    # Separate retention vs the two-pass reader from superiority over direct
    # routes. Accuracy gates come from all histories, not this timing sample.
    kept = (
        valid and maintained and 4 * total[0] <= 3 * total[1] and extra[0] <= extra[1]
    )
    wins = (
        valid
        & (extra[0] <= extra[3:])
        & (10 * hits[0] * total[3:] >= 11 * hits[3:] * total[0])
    )
    return {
        "hits": hits,
        "scoreError": error,
        "flips": flips,
        "wallMs": total / 1e6,
        "medianMs": np.median(wall, axis=0) / 1e6,
        "p95Ms": np.quantile(wall, 0.95, axis=0) / 1e6,
        "cpuMs": cpu.sum(0) / 1e6,
        "peakBytes": extra,
        "totalBytes": (base + peak).max(0),
        "rate": 1e9 * hits / total,
        "valid": np.asarray(valid),
        "kept": np.asarray(kept),
        "wins": wins,
        "efficient": np.asarray(superior & wins.all()),
    }


def report():
    import rtm_repair_memodayearlygate_data as m

    target = targets(m.read(9518)["index"], m.read(9519)["truth"][0])
    scores = m.read(9523)["scores"]
    plan, gates = m.read(9520), m.read(9525)
    models = [
        compare(
            m.read(9521 + i),
            plan,
            scores[i],
            target,
            gates["hooks"][i],
            gates["maintained"][i],
            gates["superior"][i],
        )
        for i in range(2)
    ]
    return {
        "run": 9526,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (*range(9518, 9524), 9525)],
        "arms": m.ARMS[:7],
        "layout": (
            "Backbone by arm. Fixed 32-site sample of 512 decisions. GPU resident "
            "tokens through fitted reader. Total wall and CPU ms, 16-decision median "
            "and p95 wall ms, peak extra and total allocated CUDA bytes, correct per "
            "second. Kept compares early with prior terminal (at least 25% less wall time "
            "and no peak increase, plus maintained accuracy). Wins compare early "
            "with direct routes 3-6 (10% more correct per second and no peak increase). "
            "Efficient requires all wins and R9525 superiority. All require valid paths."
        ),
    }, {k: np.stack([row[k] for row in models]) for k in models[0]}


if __name__ == "__main__":
    import rtm_repair_memodayearlygate_data as m

    m.io.save(m.file(9526, "cost"), *report())
