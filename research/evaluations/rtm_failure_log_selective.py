"""R5820. Decide whether to check a shared diagnostic mapping after reading all logs."""

import numpy as np
import rtm_failure_log_refine as refined

single = refined.pool.single
fee = single.task.FEE
REG = "7865a738a8d1a7688d32cbe3c27101d23a1aa4bb"
SOURCE = "ec4c8d00558a245b0cd71342b9cdb7097c9a4eb6321cf7793b7bff711ee1fba3"
DEST = refined.DEST.with_name("rtm-autoresearch-5820-failure-log-selective.json")
QS = (0.5, 0.75)
COUNTS = (2, 4, 8, 16, 32, 64)
BATCHES = 16384
ARMS = ("selective", "never", "always", "before")


def views(prior, z):
    # For each possible order, incorporate the local log exactly once.
    aligned = np.where(z[..., None] == single.task.PAIRS[:, 0], 0.75, 0.25)
    positive = prior * aligned
    negative = prior * (1 - aligned)
    weights = positive.sum(-1, keepdims=True)
    return positive / weights, negative / (1 - weights), weights[..., 0]


def best(p):
    e, t, c = np.moveaxis(p, -1, 0)
    skip = (e * (1 - e) + c * (1 - c)) * 0.5
    past = fee + 0.5 * t * c / (t + c)
    current = fee + 0.5 * e * t / (e + t)
    return np.minimum(skip, np.minimum(past, current)).mean(1)


def plan(prior, z, q):
    prior, z = np.asarray(prior), np.asarray(z)
    if (
        prior.shape != (*z.shape, 3)
        or z.ndim != 2
        or not z.size
        or not (prior > 0).all()
        or not np.allclose(prior.sum(-1), 1, atol=1e-12, rtol=0)
        or not 0 <= q <= 1
        or not ((z == 0) | (z == 1)).all()
    ):
        raise ValueError("Invalid observations")
    yes, no, lik = views(prior, z)
    if q in (0, 1):
        posterior = np.full(len(z), float(q))
    else:
        logit = np.log(q / (1 - q)) + (np.log(lik) - np.log1p(-lik)).sum(1)
        posterior = np.exp(-np.logaddexp(0.0, -logit))
    # Average conditional local posteriors with the batch posterior;
    # do not apply another likelihood to this mixture.
    mixed = no + posterior[:, None, None] * (yes - no)
    skip = best(mixed)
    check = posterior * best(yes) + (1 - posterior) * best(no) + fee / z.shape[1]
    return {
        "posterior": posterior,
        "pay": check < skip,
        "skipRisk": skip,
        "checkRisk": check,
    }


def actual(p, belief):
    # Use the evaluator's conditional truth distribution p to score a
    # policy constrained to use belief for choosing checks and forecasting.
    e, t, c = np.moveaxis(p, -1, 0)
    a, b, d = np.moveaxis(belief, -1, 0)
    skip = 0.5 * (e * (1 - a) ** 2 + (1 - e) * a**2 + c * (1 - d) ** 2 + (1 - c) * d**2)
    past = fee + 0.5 * (t * d**2 + c * b**2) / (b + d) ** 2
    current = fee + 0.5 * (e * b**2 + t * a**2) / (a + b) ** 2
    actions = single.task.choose(belief)
    return np.choose(actions, (skip, past, current)).mean(1)


def score(prior, z, policy, truth):
    yes, no, _ = views(prior, z)
    mixed = no + policy["posterior"][:, None, None] * (yes - no)
    positive = actual(yes, mixed)
    negative = actual(no, mixed)
    np.testing.assert_allclose(
        policy["skipRisk"],
        policy["posterior"] * positive + (1 - policy["posterior"]) * negative,
        rtol=0,
        atol=2e-12,
    )
    unverified = np.where(truth, positive, negative)
    verified = np.where(truth, best(yes), best(no)) + fee / z.shape[1]
    return unverified, verified


def summarize(x):
    return np.array([x.mean(), x.std(ddof=1) / np.sqrt(len(x))])


def simulate(q, n, before):
    rng = np.random.default_rng(np.random.SeedSequence([582001, int(100 * q), n]))
    mass, prior = single.population()
    order = rng.random(BATCHES) < q
    ids = rng.choice(len(mass), size=(BATCHES, n), p=mass).astype(np.uint16)
    past = rng.random(ids.shape) >= prior[ids, 0]
    log = past ^ (rng.random(ids.shape) < 0.25) ^ (~order[:, None])
    records = []
    for i in range(0, BATCHES, 512):
        sl = slice(i, i + 512)
        h = prior[ids[sl]]
        policy = plan(h, log[sl], q)
        skip, checked = score(h, log[sl], policy, order[sl])
        records.append({**policy, "hiddenSkip": skip, "hiddenChecked": checked})
    data = {key: np.concatenate([r[key] for r in records]) for key in records[0]}
    buy = np.column_stack(
        [
            data["pay"],
            np.zeros(BATCHES, bool),
            np.ones(BATCHES, bool),
            np.full(BATCHES, before, bool),
        ]
    )
    expected = np.where(buy, data["checkRisk"][:, None], data["skipRisk"][:, None])
    realized = np.where(
        buy, data["hiddenChecked"][:, None], data["hiddenSkip"][:, None]
    )
    gain = expected[:, 3] - expected[:, 0]
    if (expected[:, 0:1] > expected + 1e-12).any():
        raise ArithmeticError("Nonoptimal selective choice")
    return (
        {
            "q": q,
            "n": n,
            "before": int(before),
            "pay": float(buy[:, 0].mean()),
            "expected": expected.mean(0).tolist(),
            "hidden": realized.mean(0).tolist(),
            "audit": summarize(realized[:, 0] - expected[:, 0]).tolist(),
            "gain": summarize(gain).tolist(),
            "hiddenGain": summarize(realized[:, 3] - realized[:, 0]).tolist(),
        },
        {"order": order, "ids": ids, "log": log, **data},
    )


def report():
    previous = single.task.load(refined.DEST, SOURCE)
    cells = []
    arrays = {}
    for q in QS:
        for n in COUNTS:
            before = previous["decision"][single.Q.index(q), n - 1]
            if before not in (0, 1):
                raise ValueError("Unknown pre-batch baseline")
            meta, data = simulate(q, n, before)
            arrays.update({f"c{len(cells)}_{k}": v for k, v in data.items()})
            cells.append(meta)
    main = next(x for x in cells if x["q"] == 0.5 and x["n"] == 8)
    mean, se = main["gain"]
    return (
        {
            "run": 5820,
            "registration": REG,
            "source": SOURCE,
            "batches": BATCHES,
            "arms": ARMS,
            "primary": [0.5, 8],
            "passed": bool(mean >= 0.0001 and mean - 3 * se > 0),
            "cells": cells,
            "axes": "c{index}_ fields per cell in order; ids and log=batch,item; order hidden from plan; expected and hidden by arm; gain=before minus selective [mean,paired SE]; audit=hidden minus expected for selective [mean,SE]",
        },
        arrays,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    single.task.save(DEST, *report())
