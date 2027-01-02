"""R8652. Exact two-outcome mixture for independent diagnostic mistakes."""

import numpy as np
import rtm_repair_memodaynoise_data as data
from rtm_repair_memodayboth_grade import SEED, _interval
from rtm_repair_memodayboth_policy import write
from rtm_repair_memodayprobe_service import observe


def replay(first, tables, accept, pairs, service):
    observed = service["observed"]
    good = observed == service["candidates"][:, 0]
    if accept.shape != good.shape or np.any(accept & (observed < 0)):
        raise ValueError("Only accepted probe results can update a date")
    both = []
    for honor in (good, ~good):
        rows = []
        for i, values in enumerate(tables):
            outcomes = []
            for j in range(6):
                mask = honor[i, :, j]
                base = first[i, :, 8 if j % 2 else 0]
                new = (
                    pairs.T[(~mask).astype(int)]
                    if j % 2
                    else write(np.where(mask, 1, -1), pairs, values)
                )
                outcomes.append(np.where(accept[i, :, j, :, None], new, base))
            outcomes.extend([first[i, :, 0], first[i, :, 8]])
            rows.append(np.stack(outcomes, axis=1))
        both.append(np.stack(rows))
    return both


def rates(clean, wrong, perm, target):
    order = perm.argsort()
    a = clean[:, :, :, order] == target
    b = wrong[:, :, :, order] == target
    denom = np.array([512, 128, 128])[:, None] * 32
    results = []
    for p in data.PROB:
        h = (a * (1 - p) + b * p).reshape(2, 3, 8, 32, 2, 4, 2, 32)
        joined = np.prod(h, axis=6)
        cells = np.stack(
            [
                h.sum((5, 6)),
                joined.take([0, 3], axis=5).sum(5),
                joined.take([1, 2], axis=5).sum(5),
            ],
            axis=2,
        )
        results.append(cells.sum((4, 5, 6)) / denom)
        if p == 0.25:
            interval = _interval(cells.sum(axis=(1, 5)), 3 * denom)
    seeds = np.stack(results, axis=2)
    mean = seeds.mean(1)
    delta = mean[:, 2, :, :1] - mean[:, 2, :, 1:]
    low = interval[..., 0]
    passed = (delta[:, 0] >= 0.02) & (low[:, 0] > 0) & (low[:, 1:] > -0.02).all(1)
    return {
        "rate": mean,
        "bySeed": seeds,
        "delta": delta,
        "interval": interval,
        "passed": passed,
    }


def thresholds(y):
    # p* solves E[score after override] = score before the same checks.
    top, bottom = y[:, :, 0, 0, :6], y[:, :, -1, 0, :6]
    start = y[:, :, 0, 0, [6, 7, 6, 7, 6, 7]]
    loss = top - bottom
    if np.any(loss <= 0) or (top < start).any() or (bottom > start).any():
        raise ValueError(
            "Only identifiable, effective checks have a unique break-even error rate"
        )
    return (top - start) / loss, (top.sum(1) - start.sum(1)) / loss.sum(1)


def report():
    perm = data.prior.permutation()
    mask = data.read(8651)
    service = observe(mask["ask"], perm)
    pairs = data.prior.read(8642)["test"]
    target = data.prior.read(8646)["target"]
    first = data.prior.read(8645)["prediction"]
    tables = [data.prior.read(n)["values"].argmax(-1) for n in (8643, 8644)]
    clean, wrong = replay(first, tables, mask["accept"], pairs, service)
    out = rates(clean, wrong, perm, target)
    by_seed, threshold = thresholds(out["bySeed"])
    out.update(service)
    out.update(
        clean=clean,
        wrong=wrong,
        bySeedThreshold=by_seed,
        threshold=threshold,
        accepted=mask["accept"].sum(-1),
    )
    return {
        "run": 8652,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8641, 8642, 8643, 8644, 8645, 8646, 8651)],
        "arms": data.ARMS,
        "seed": SEED,
        "probabilities": data.PROB,
        "layout": "Ordering is shuffled on date arrays, canonical on metric inputs. Compute exact expectation before bootstrapping.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8652, "score"), *report())
