"""R1906. Separate process identification, delivery correction and hindsight switching."""

import json

import numpy as np
import rtm_carry_delivery_mixture_score as trial
import torch

run = trial.run
LOCK = "8951d4b60c36c5e4ef4f82603c9c31fcc28db1bf92cb0b8c9e27e5e9477f3302"


def endpoint(p, y, q):
    assert np.isin(y, [0, 1]).all()
    best = np.where(y, p.max(0), p.min(0))
    loss = (best - y) ** 2
    np.testing.assert_allclose(loss, ((p - y) ** 2).min(0), rtol=0, atol=1e-15)
    return q @ loss


def report():
    doc = trial.load(LOCK)
    _, _, matched, y, phase, novel = trial.prior.prev.source.direct.load()
    groups = trial.masks(doc, matched, phase, novel)
    draws = trial.prior.prev.paired.draws()
    risk = trial.losses(doc, y)
    i = trial.CASES.index
    k = run.NAMES.index
    process = sum(
        w * risk[i(c), k(name)]
        for w, c, name in (
            (0.5, "original", "accept"),
            (0.25, "iid20", "iid20"),
            (0.25, "persistent", "persistent"),
        )
    )
    truth = risk[i("original"), k("accept")]
    main = risk[i("mixture"), k("mixture")]
    interval = risk[i("mixture"), k("interval")]
    pair = np.empty_like(main)
    full = np.empty_like(main)
    q = doc["priors"][k("mixture")]
    choices = [k(s) for s in ("mixture", "interval", "accept", "ignore", "iid10")]
    for j, seq in enumerate(doc["steps"]):
        idx = run.indices(seq, doc["offsets"][j], doc["original"][j])
        a = doc["predictions"][:, idx][choices]
        labels = y.reshape(-1, 64)[j]
        pair.reshape(-1, 64)[j] = endpoint(a[:2], labels, q)
        full.reshape(-1, 64)[j] = endpoint(a, labels, q)
    assert (full <= pair + 1e-12).all() and (
        pair <= np.minimum(main, interval) + 1e-12
    ).all()

    def stats(loss):
        delta = main - loss
        return {
            "panels": delta.mean((1, 2)).tolist(),
            "brier": float(loss.mean()),
            "gainVsInterval": float((interval - loss).mean()),
            **{
                k: trial.prior.prev.paired.estimate(delta, draws, m)
                for k, m in groups.items()
            },
        }

    rows = {
        k: stats(v)
        for k, v in (
            ("knownProcess", process),
            ("knownErrors", truth),
            ("pair", pair),
            ("five", full),
        )
    }
    predicted = (
        min(rows["knownProcess"]["panels"])
        < 0.0005
        <= min(rows["knownErrors"]["panels"])
    )
    return {
        "run": 1906,
        "source": LOCK,
        "newTargets": 0,
        "development": True,
        "diagnostic": True,
        "rows": rows,
        "predictionMet": predicted,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
