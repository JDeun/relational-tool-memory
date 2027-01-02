"""R8966. Count exact-source recovery, calibration and repeated checks."""

import numpy as np
import rtm_repair_memodaymigration_data as data


def summarize(obs, lock, truth):
    hit = lock["pred"] == truth["source"][:, :, None]
    hits = hit.sum(-1)
    changed_hits = (hit * obs["changed"][None, :, None]).sum(-1)
    brier = ((lock["prob"] - truth["source"][:, :, None]) ** 2).mean(-1)
    actions = lock["actions"]
    repeats = (np.diff(np.sort(actions, axis=-1), axis=-1) == 0).sum((-1, -2))
    diff = hits[:, :, 3, None] - hits
    delta = diff.mean(1)
    draws = np.random.default_rng(896404).integers(128, size=(4096, 128))
    weights = np.zeros((4096, 128), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draws), 1)
    boot = diff.transpose(0, 2, 1) @ weights.T / 128
    ci = np.quantile(boot, [0.025, 0.975], axis=-1).transpose(1, 2, 0)
    return {
        "hits": hits,
        "changedHits": changed_hits,
        "brier": brier,
        "repeatCalls": repeats,
        "meanHits": hits.mean(1),
        "meanBrier": brier.mean(1),
        "meanRepeat": repeats.mean(1),
        "delta": delta,
        "ci": ci,
        "poolPass": ((delta[:, [5, 6]] >= 0.5) & (ci[:, [5, 6], 0] > 0)).all(1),
        "retryPass": (delta[:, 2] >= 0.25) & (ci[:, 2, 0] > 0),
    }


def report():
    obs, lock = data.read(8964), data.read(8965)
    return {
        "run": 8966,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8964, 8965)],
        "seed": 896404,
        "arms": data.ARMS,
        "regimes": data.REGIMES,
        "layout": "Counts by regime, world, method. Repeats are checks after first inspection of a policy within the world. Paired intervals in correct source counts, free minus each method. Old uses hard outputs for Brier.",
    }, summarize(obs, lock, data.labels(obs["seeds"]))


if __name__ == "__main__":
    data.io.save(data.file(8966, "score"), *report())
