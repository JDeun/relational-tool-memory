"""R9040. Evaluate paired causes and the observational upper bound."""

import numpy as np
import rtm_repair_memodaytwincause_data as data


def truth():
    true = []
    for r, rates in enumerate(data.RATES):
        with data.Service(data.generate(512, 903711 + r, *rates)) as db:
            true.append(db.truth())
    return np.stack(true)


def summarize(lock, target):
    pred = lock["pred"]
    report = lock["report"]
    if pred.shape != (4, 7, 2, 512, 8) or target.shape != (4, 2, 512, 8, 8):
        raise ValueError("Incomplete paired test")
    corrected = report[:, None, None] ^ pred[..., None]
    pair = (corrected == target[:, None]).sum((-1, -2)).mean(2)
    disagreement = (target[:, 0] != target[:, 1]).sum((-1, -2))
    bound = 64 - disagreement / 2
    if not np.array_equal(pred[:, 6, 0], pred[:, 6, 1]) or np.any(pair[:, 6] > bound):
        raise ValueError("Observation-only path violates paired symmetry")
    delta = pair[:, :1] - pair
    samples = np.random.default_rng(903740).integers(512, size=(4096, 512))
    means = np.stack([row[:, samples].mean(-1) for row in delta])
    ci = np.moveaxis(np.quantile(means, [0.025, 0.975], axis=-1), 0, -1)
    gap = delta.mean(-1)
    wins = (gap >= 1) & (ci[..., 0] > 0)
    return {
        "hits": pair.mean(-1),
        "delta": gap,
        "ci": ci,
        "passed": wins[:, 1:3].all(-1),
        "strong": wins[:, 1:6].all(-1),
        "ceiling": bound.mean(-1),
    }


def report():
    return {
        "run": 9040,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9037, 9039)],
        "seed": 903740,
        "arms": data.ARMS,
        "layout": "Reconstruct true policy answers from SQL and apply each estimated monitor correction to public diagnostics. Empirical observational upper bound and twin-clustered intervals.",
    }, summarize(data.read(9039), truth())


if __name__ == "__main__":
    data.io.save(data.file(9040, "score"), *report())
