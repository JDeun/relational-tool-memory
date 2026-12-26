"""R9495. Matched time to sixteen binary scores, including the fitted reader."""

import numpy as np
import rtm_repair_memodaytailcost_plan as m
import rtm_repair_memodaytailpair_data as pair


def targets(index, truth):
    site = np.arange(32)
    side = (truth[site // 16, site] < 0).astype(int)
    return pair.focus.labels(index).reshape(16, 16, 2)[site % 16, :, side]


def compare(raw, plan, lengths, reference, labels):
    site = np.arange(32)
    scores = raw["scores"]
    ns, base = raw["ns"], raw["base"]
    if (
        scores.shape != (32, 5, 16)
        or scores.dtype != np.float32
        or ns.shape != (32, 5, 3)
        or base.shape != (32, 5)
        or not all(np.isfinite(x).all() for x in raw.values())
        or min(ns.min(), base.min()) <= 0
    ):
        raise ValueError("Missing or invalid timing, allocation or score measurements")
    expected = np.stack([reference[a, plan["tick"], site % 16] for a in m.IDS], axis=1)
    error = np.abs(scores - expected).max((0, 2))
    flips = ((scores > 0) != (expected > 0)).sum((0, 2))
    same = all(np.array_equal(raw[k], plan[k]) for k in ("tick", "order"))
    valid = (
        same
        and np.array_equal(raw["lengths"], lengths[site % 16])
        and (error <= 1e-4).all()
        and not flips.any()
    )
    hits = ((scores > 0) == labels[:, None, :]).sum((0, 2))
    wall, cpu, peak = np.moveaxis(ns, 2, 0)
    total = wall.sum(0)
    extra = peak.max(0)
    # Cross multiply to retain ties at the inclusive 10% throughput threshold.
    wins = (
        valid
        & (hits[0] >= hits[1:])
        & (extra[0] <= extra[1:])
        & (10 * hits[0] * total[1:] >= 11 * hits[1:] * total[0])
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
        "wins": wins,
        "efficient": wins.all(),
    }


def report():
    labels = targets(pair.read(9482)["index"], pair.read(9483)["truth"][0])
    scores = pair.read(9489)["scores"]
    plan = m.read(9492)
    models = [
        compare(
            m.read(9493 + i), plan, pair.read(9487 + i)["lengths"], scores[i], labels
        )
        for i in range(2)
    ]
    return {
        "run": 9495,
        "registration": m.REG,
        "sources": [
            m.PINS[n] for n in (9482, 9483, 9487, 9488, 9489, 9492, 9493, 9494)
        ],
        "arms": m.ARMS,
        "layout": (
            "Backbone by arm. One mixed 32-site sample, 512 decisions per arm. "
            "Total wall and CPU ms, 16-decision median and p95 wall ms, maximum "
            "additional and total allocated CUDA bytes, correct per second. "
            "From resident tokens through reader, excluding SQL, tokenization and "
            "host transfer. Wins compare shift to each remaining arm in order. "
            "Efficient requires valid scores, routing and lengths plus all four wins."
        ),
    }, {k: np.stack([row[k] for row in models]) for k in models[0]}


if __name__ == "__main__":
    m.io.save(m.file(9495, "score"), *report())
