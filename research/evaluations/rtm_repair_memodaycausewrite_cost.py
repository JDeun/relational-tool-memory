"""R9627. Matched resource use for the sealed source and cause decisions."""

import numpy as np
import rtm_repair_memodaycausewrite_data as m
from rtm_repair_memodayearlygate_cost import targets

DIRECT = (1, 2, 3, 4, 5, 9, 10)


def schedule(ticks, cause):
    """The two halves of the sample use different twins of the first history."""
    sites = np.arange(32)
    if any(
        x.shape != (512, 2, 2, 4, 32)
        or x.dtype.kind not in "iu"
        or not np.isin(x, (0, 1, 2)).all()
        for x in (ticks, cause)
    ):
        raise ValueError("Invalid source or cause grid")
    rng = np.random.default_rng(961901)
    return {
        "tick": ticks[0, 0, sites // 16, 1, sites],
        "cause": cause[0, 0, sites // 16, 1, sites],
        "order": np.stack([rng.permutation(11) for _ in sites]),
    }


def compare(raw, plan, reference, answers, hooks, superior):
    scores, ns, base = raw["scores"], raw["ns"], raw["base"]
    tick, cause, order = (plan[key] for key in ("tick", "cause", "order"))
    lengths = raw["lengths"]
    if (
        scores.shape != (32, 11, 16)
        or scores.dtype != np.float32
        or ns.shape != (32, 11, 3)
        or base.shape != (32, 11)
        or ns.dtype != np.int64
        or base.dtype != np.int64
        or min(ns.min(), base.min()) <= 0
        or lengths.shape != (16, 2)
        or raw["timedLengths"].shape != (32, 2)
        or lengths.min() <= 0
        or (lengths[:, 0] > lengths[:, 1]).any()
        or any(
            raw[k].dtype.kind not in "iu" for k in ("lengths", "timedLengths", "order")
        )
        or any(raw[k].dtype != np.uint8 for k in ("tick", "cause"))
        or any(
            x.shape != (32,)
            or x.dtype.kind not in "iu"
            or not np.isin(x, (0, 1, 2)).all()
            for x in (tick, cause)
        )
        or order.shape != (32, 11)
        or order.dtype.kind not in "iu"
        or not (np.sort(order, axis=1) == np.arange(11)).all()
        or reference.shape != (24, 3, 3, 16, 16)
        or answers.shape != (32, 16)
        or not np.isin(answers, (0, 1)).all()
        or not np.isfinite(reference).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid timing observations or reference grid")
    ctx = np.arange(32) % 16
    ref = reference[
        np.array(m.TIMED)[None, :], cause[:, None], tick[:, None], ctx[:, None]
    ]
    errors = np.max(np.abs(scores.astype(float) - ref), axis=(0, 2))
    flips = ((scores > 0) != (ref > 0)).sum((0, 2))
    valid = (
        hooks
        and all(np.array_equal(raw[k], plan[k]) for k in ("tick", "cause", "order"))
        and np.array_equal(raw["timedLengths"], lengths[ctx])
        and (errors <= 1e-4).all()
        and not flips.any()
    )
    hits = ((scores > 0) == answers[:, None, :]).sum((0, 2))
    wall, cpu, peak = np.moveaxis(ns, 2, 0)
    elapsed = wall.sum(0)
    extra = peak.max(0)
    # Use integer cross-products to include exact 10% gains.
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
        "rate": 1e9 * hits / elapsed,
        "wallMs": elapsed / 1e6,
        "cpuMs": cpu.sum(0) / 1e6,
        "medianMs": np.median(wall, axis=0) / 1e6,
        "p95Ms": np.quantile(wall, 0.95, axis=0) / 1e6,
        "peakBytes": extra,
        "totalBytes": (base + peak).max(0),
        "scoreError": errors,
        "flips": flips,
        "wins": wins,
        "valid": np.asarray(valid),
        "efficient": np.asarray(superior and wins.all()),
    }


def report():
    answers = targets(m.read(9617)["index"], m.read(9618)["truth"][0])
    policy, verified = m.read(9624), m.read(9626)
    plan = schedule(policy["ticks"], policy["cause"])
    models = [
        compare(
            m.read(9622 + i),
            plan,
            policy["scores"][i],
            answers,
            verified["hooks"][i],
            verified["superior"][i],
        )
        for i in range(2)
    ]
    return {
        "run": 9627,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9617, 9618, 9622, 9623, 9624, 9626)],
        "arms": [m.ARMS[j] for j in m.TIMED],
        "profiles": m.TIMED,
        "comparators": DIRECT,
        "seed": 961901,
        "layout": "Model by timed path. First independent stale DP history, 32 batches of 16 decisions. Wall and CPU totals in ms, median and p95 batch ms, peak incremental and total allocated bytes, hits per second. Wins require valid execution, at least 10% greater hit rate and no additional peak increase. Efficiency also requires R9626 superiority.",
    }, {k: np.stack([row[k] for row in models]) for k in models[0]}


if __name__ == "__main__":
    m.io.save(m.file(9627, "cost"), *report())
