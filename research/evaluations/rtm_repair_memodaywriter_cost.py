"""R9560. Compare eight live paths on the same 512 decisions."""

import numpy as np
from rtm_repair_memodayearlygate_cost import targets


def compare(raw, plan, reference, answers, hooks, superior):
    scores, ns, base = raw["scores"], raw["ns"], raw["base"]
    lengths = raw["lengths"]
    tick, order = plan["tick"], plan["order"]
    if (
        scores.shape != (32, 8, 16)
        or scores.dtype != np.float32
        or ns.shape != (32, 8, 3)
        or base.shape != (32, 8)
        or ns.dtype.kind != "i"
        or base.dtype.kind != "i"
        or min(ns.min(), base.min()) <= 0
        or lengths.shape != (16, 2)
        or lengths.min() <= 0
        or (lengths[:, 0] > lengths[:, 1]).any()
        or tick.shape != (32,)
        or tick.dtype.kind not in "iu"
        or not np.isin(tick, np.arange(9)).all()
        or order.shape != (32, 8)
        or not (np.sort(order, axis=1) == np.arange(8)).all()
        or reference.shape != (10, 9, 16, 16)
        or answers.shape != (32, 16)
        or not np.isfinite(scores).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Invalid writer timing, allocation, plan or predictions")
    contexts = np.arange(32) % 16
    expected = reference[:8, tick, contexts].swapaxes(0, 1)
    error = np.abs(scores.astype(np.float64) - expected).max((0, 2))
    flips = ((scores > 0) != (expected > 0)).sum((0, 2))
    valid = (
        hooks
        and all(np.array_equal(raw[k], plan[k]) for k in ("tick", "order"))
        and np.array_equal(raw["timedLengths"], lengths[contexts])
        and (error <= 1e-4).all()
        and not flips.any()
    )
    hits = ((scores > 0) == answers[:, None, :]).sum((0, 2))
    wall, cpu, peak = np.moveaxis(ns, 2, 0)
    total = wall.sum(0)
    extra = peak.max(0)
    # The timing sample sets the rates. All histories set the accuracy gate.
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
        "wins": wins,
        "efficient": np.asarray(superior & wins.all()),
    }


def report():
    import rtm_repair_memodaywriter_data as m

    answers = targets(m.read(9550)["index"], m.read(9551)["truth"][0])
    plan, scores, gates = m.read(9552), m.read(9557)["scores"], m.read(9559)
    models = [
        compare(
            m.read(9555 + i),
            plan,
            scores[i],
            answers,
            gates["hooks"][i],
            gates["superior"][i],
        )
        for i in range(2)
    ]
    return {
        "run": 9560,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9550, 9551, 9552, 9555, 9556, 9557, 9559)],
        "arms": m.ARMS[:8],
        "layout": (
            "Backbone by arm, 32 sites of 16 decisions at one trust level each. "
            "GPU tokens through scores. Total elapsed and CPU ms, batch median "
            "and p95 elapsed ms, peak extra and total CUDA bytes, correct per "
            "second. Arms 3-7 must each be beaten by at least 10% in rate with "
            "no extra peak increase. Efficiency also requires R9559 superiority."
        ),
    }, {k: np.stack([row[k] for row in models]) for k in models[0]}


if __name__ == "__main__":
    import rtm_repair_memodaywriter_data as m

    m.io.save(m.file(9560, "cost"), *report())
