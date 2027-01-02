"""R1208. Expected effect of a non-target check on a retained rule's predictions."""

from functools import partial

import numpy as np
import rtm_trust_adapt_score as prev
import torch

plan, b, root = prev.plan, prev.b, prev.root
PATH = root / "rtm-autoresearch-1208-forecasts.json.gz"
NAMES = ("retained", "present", "average", "identity")


def basis():
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    x = weights.models[0].numpy()
    assert x.shape == (2, 99, 16, 16)
    bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
    projected = (x @ bits).transpose(1, 0, 2, 3).reshape(99, 128)
    assert projected.min() >= 0 and projected.max() <= 1
    return projected


def effects(projection, table, options, prob, quiet, old, new, fault):
    mass = table.sum((0, 2))
    stable = quiet * prob
    result = []
    for i, (_, base, same) in enumerate(options):
        common = stable * same + fault * base.sum(1)
        posterior = np.stack((common + same * old, common + same * new))
        assert mass[i] > 0 and np.max(np.abs(posterior.sum(1) - mass[i])) < 1e-12
        result.append(posterior / mass[i])
    delta = result[1] - result[0]
    pr = mass / mass.sum()
    variance = float(pr[0] * pr[1])
    impact = variance * np.square(delta @ projection).mean(1)
    return {
        "retained": float(impact[0]),
        "present": float(impact[1]),
        "average": float(impact.mean()),
        "identity": float(variance * (delta[0] @ delta[0])),
    }


def prepare():
    original = b.fresh.read(plan.PATH)
    assert plan.digest(original) == prev.LOCK
    projection = basis()
    scorer = partial(effects, projection)
    fit = plan.price.train(scorer, NAMES)
    extra = {k: fit["prices"].pop(k) for k in NAMES}
    sample = [[[row.pop(k) for k in NAMES] for row in path] for path in fit["scores"]]
    assert plan.digest(fit) == plan.PRICES
    print("training replay verified", flush=True)
    fresh = plan.prepare(scorer, extra)
    cuts = {k: fresh["firstDifference"].pop(k) for k in NAMES}
    paths = [{k: row.pop(k) for k in NAMES} for row in fresh["paths"]]
    assert fresh == original and plan.digest(fresh) == prev.LOCK
    return {
        "run": 1208,
        "source": prev.LOCK,
        "profiles": plan.digest(projection.tolist()),
        "order": list(NAMES),
        "training": sample,
        "prices": extra,
        "firstDifference": cuts,
        "paths": paths,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    raw = prepare()
    b.fresh.write(PATH, raw)
    print(plan.digest(raw))
