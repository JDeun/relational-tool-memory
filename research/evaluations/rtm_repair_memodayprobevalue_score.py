"""R9017. Compare how third checks are allocated under a shared probe budget."""

import numpy as np
import rtm_repair_memodayprobevalue_data as data

SEED = 901405


def _intersection(selected):
    if (
        selected.shape != (3, 512, 7, 8)
        or selected.dtype != np.bool_
        or not (selected.sum(-1) == 4).all()
    ):
        raise ValueError("Each arm must select four of eight groups in each world")
    learned = selected[:, :, :1]
    if not (selected[:, :, [3, 6]] == learned).all():
        raise ValueError("Same-query controls must reuse the learned selection")
    return (learned & selected).sum(-1).mean(1)


def _interval(delta):
    # One draw retains all policies, methods and reliability levels in a world.
    draws = np.random.default_rng(SEED).integers(512, size=(4096, 512))
    counts = np.zeros_like(draws)
    np.add.at(counts, (np.arange(4096)[:, None], draws), 1)
    resampled = delta.transpose(0, 2, 1) @ counts.T / 512
    return np.moveaxis(np.quantile(resampled, (0.025, 0.975), axis=-1), 0, -1)


def summarize(lock, source):
    if (
        source.shape != (3, 512, 64)
        or source.dtype.kind not in "iu"
        or not np.isin(source, (0, 1)).all()
    ):
        raise ValueError("Expected binary source labels for all settings and worlds")
    prob = lock["prob"]
    if (
        prob.shape != (3, 512, 7, 64)
        or prob.dtype != np.float64
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (prob > 1).any()
    ):
        raise ValueError("Expected complete float64 source probabilities")
    agreement = _intersection(lock["selected"])
    target = source[:, :, None, :]
    hits = ((prob > 0.5 + 1e-12) == target).sum(-1)
    paired = hits[:, :, :1] - hits
    delta = paired.mean(1)
    ci = _interval(paired)
    wins = (delta >= 0.5) & (ci[..., 0] > 0)
    passed = wins[:, 1:3].all(1)
    return {
        "meanHits": hits.mean(1),
        "brier": np.square(prob - target).mean((1, 3)),
        "delta": delta,
        "ci": ci,
        "agreement": agreement,
        "passed": passed,
        "strong": passed & wins[:, 4:7].all(1),
    }


def report():
    seeds = data.read(9014)["seeds"]
    lock = data.read(9016)
    return {
        "run": 9017,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9014, 9015, 9016)],
        "seed": SEED,
        "arms": data.ARMS,
        "layout": (
            "Reliability 0.9, 0.7, 0.5 by arm. Hits count correct sources per "
            "64 policies. Differences subtract each arm from learned with paired "
            "world intervals. Agreement counts shared third checks out of four."
        ),
    }, summarize(lock, data.labels(seeds))


if __name__ == "__main__":
    data.io.save(data.file(9017, "score"), *report())
