"""R9606. Time one-pass graded writing against four matched direct paths."""

import numpy as np
from rtm_repair_memodayearlygate_cost import targets

PROFILE = (0, 3, 4, 1, 13, 14, 25)
DIRECT = (1, 2, 4, 5)


def schedule(old, prob):
    """First independent stale DP history, using one twin per half."""
    if (
        old.shape != (32,)
        or prob.shape != (2, 32)
        or not np.isin(old, (-1, 1)).all()
        or not ((prob >= 0) & (prob <= 1)).all()
    ):
        raise ValueError("Invalid priors or posteriors")
    site = np.arange(32)
    flip = prob[site // 16, site]
    tick = 4 + 4 * old * np.sign(0.5 - flip)
    rng = np.random.default_rng(960401)
    return {
        "tick": tick.astype(np.uint8),
        "order": np.stack([rng.permutation(7) for _ in site]),
    }


def compare(raw, plan, policy, lengths, answers, hooks, superior):
    scores, ns, base = raw["scores"], raw["ns"], raw["base"]
    tick, order = plan["tick"], plan["order"]
    reference, prob, level = (policy[k] for k in ("scores", "prob", "level"))
    if (
        scores.shape != (32, 7, 16)
        or scores.dtype != np.float32
        or ns.shape != (32, 7, 3)
        or base.shape != (32, 7)
        or raw["lengths"].shape != (32, 2)
        or raw["prob"].shape != (32, 3, 16)
        or raw["prob"].dtype != np.float64
        or raw["level"].shape != (32, 3, 16)
        or any(raw[k].dtype != np.int64 for k in ("ns", "base", "lengths", "level"))
        or min(ns.min(), base.min()) <= 0
        or lengths.shape != (16, 2)
        or lengths.dtype.kind not in "iu"
        or lengths.min() <= 0
        or (lengths[:, 0] > lengths[:, 1]).any()
        or tick.shape != (32,)
        or tick.dtype.kind not in "iu"
        or not np.isin(tick, (0, 4, 8)).all()
        or order.shape != (32, 7)
        or order.dtype.kind not in "iu"
        or not (np.sort(order, axis=1) == np.arange(7)).all()
        or raw["tick"].dtype.kind not in "iu"
        or raw["order"].dtype.kind not in "iu"
        or reference.shape != (26, 3, 16, 16)
        or answers.shape != (32, 16)
        or not np.isin(answers, (0, 1)).all()
        or not np.isfinite(reference).all()
        or not np.isfinite(scores).all()
        or prob.shape != (16, 16)
        or level.shape != (16, 16)
        or not np.isin(level, (0, 1, 2)).all()
        or not all(((a >= 0) & (a <= 1)).all() for a in (prob, raw["prob"]))
    ):
        raise ValueError("Invalid timing sample, scores or graded selector")
    ctx = np.arange(32) % 16
    ref = reference[np.array(PROFILE)[None, :], tick[:, None] // 4, ctx[:, None]]
    errors = np.max(np.abs(scores.astype(float) - ref), axis=(0, 2))
    flips = ((scores > 0) != (ref > 0)).sum((0, 2))
    valid = (
        hooks
        and all(np.array_equal(raw[k], plan[k]) for k in ("tick", "order"))
        and np.array_equal(raw["lengths"], lengths[ctx])
        and (np.abs(raw["prob"] - prob[ctx, None, :]) <= 1e-9).all()
        and (raw["level"] == level[ctx, None, :]).all()
        and (errors <= 1e-4).all()
        and not flips.any()
    )
    hits = ((scores > 0) == answers[:, None, :]).sum((0, 2))
    wall, cpu, peak = np.moveaxis(ns, 2, 0)
    elapsed = wall.sum(0)
    extra = peak.max(0)
    # Compare hit rates exactly at the 10% boundary.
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
        "valid": np.asarray(valid),
        "wins": wins,
        "efficient": np.asarray(superior and wins.all()),
        "speedup": elapsed[6] / elapsed[0],
    }


def report():
    import rtm_repair_memodaymixcost_data as m
    import rtm_repair_memodaymixgain_fit as prior
    import rtm_repair_memodayselectgain_data as panel

    bank = panel.read(9587)
    answers = targets(panel.read(9586)["index"], bank["truth"][0])
    plan = schedule(bank["old"][0], bank["prob"][0, 0, :, 1, 4])
    policy, gates = prior.read(9599), prior.read(9601)
    hooks = panel.read(9595)["hooks"] & gates["reproduced"]
    models = [
        compare(
            m.read(9604 + i),
            plan,
            {k: v[i] for k, v in policy.items()},
            panel.read(9591 + i)["lengths"],
            answers,
            hooks[i],
            gates["superior"][i],
        )
        for i in range(2)
    ]
    return {
        "run": 9606,
        "registration": m.REG,
        "sources": [
            m.PINS[k] for k in (9586, 9587, 9591, 9592, 9595, 9599, 9601, 9604, 9605)
        ],
        "arms": m.ARMS,
        "profiles": PROFILE,
        "comparators": DIRECT,
        "seed": 960401,
        "layout": "Model by timed arm. 32 batches of 16 decisions. Totals in ms, median and p95 batch ms, peak incremental and total allocated bytes, hits per second. Speedup is contrast wall time divided by graded wall time. Wins require valid execution, at least 10% more hits per second and no higher peak incremental allocation. Efficiency also requires R9601 superiority.",
    }, {k: np.stack([row[k] for row in models]) for k in models[0]}


if __name__ == "__main__":
    import rtm_repair_memodaymixcost_data as m

    m.io.save(m.file(9606, "cost"), *report())
