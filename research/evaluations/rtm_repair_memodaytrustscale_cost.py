"""R9665. Matched costs of a signed reliability write and six controls."""

import numpy as np
import rtm_repair_memodaytrustscale_data as m
from rtm_repair_memodayearlygate_cost import targets

DIRECT = (1, 2, 3, 4, 5)


def compare(raw, plan, reference, answers, hooks, superior):
    scores, ns, base = raw["scores"], raw["ns"], raw["base"]
    tick, cause, order = (plan[key] for key in ("tick", "cause", "order"))
    lengths = raw["lengths"][0]
    if (
        scores.shape != (32, 7, 16)
        or scores.dtype != np.float32
        or ns.shape != (32, 7, 3)
        or base.shape != (32, 7)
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
            or not np.isin(x, range(9)).all()
            for x in (tick, cause)
        )
        or cause.max() > 2
        or order.shape != (32, 7)
        or order.dtype.kind not in "iu"
        or not (np.sort(order, axis=1) == np.arange(7)).all()
        or reference.shape != (7, 3, 9, 16, 16)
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
    answers = targets(m.prev.read(9648)["index"], m.prev.read(9649)["truth"][0])
    plan, seal, gates = map(m.read, (9659, 9662, 9664))
    rows = [
        compare(
            m.read(9660 + i),
            plan,
            seal["scores"][0, i],
            answers,
            gates["hooks"][0, i],
            gates["internal"][0, i],
        )
        for i in range(2)
    ]
    return m.meta(
        9665,
        [9648, 9649, 9659, 9660, 9661, 9662, 9664],
        "Primary panel only. 32 sites with 16 questions each, matched first partial stale sample. Synchronized timing from prepared tokens and route to binary scores, excluding copies. Peak CUDA bytes and wall and CPU ms.",
        arms=m.ARMS[:7],
        comparators=DIRECT,
        seed=966501,
    ), {k: np.stack([row[k] for row in rows]) for k in rows[0]}


if __name__ == "__main__":
    m.io.save(m.file(9665, "cost"), *report())
