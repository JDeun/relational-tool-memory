"""Protect public replies without consulting the actual type."""

import json

import numpy as np
import rtm_repair_memodaydory_cloverbridgetern as c
from rtm_repair_memodaydory_cloverbridgetern import g, t

SEEDS = range(170701001, 170701005)


def guard(public, base, answer):
    return np.where(public == base, base, answer)


def contrasts(x, base, answer):
    public = g.general(x.x)
    safe = guard(public, base, answer)
    strict = np.where(answer == public, base, safe)
    opposite = np.where(answer == public, base, answer)
    assert np.array_equal(safe == public, (base == public) | (answer == public))
    assert np.array_equal(strict == public, base == public)
    return {
        "memory": safe,
        "independent": base,
        "dynamic": answer,
        "strict": strict,
        "opposite": opposite,
    }


def trial(seed, k, trained, n=2048):
    coef, model = trained
    w, j, y, x = c.draw(seed, k, n)
    parts = c.channels(x, model)
    r, ref, err = c.validate(parts, w, j, y, coef)
    rows = c.controls(w, j, y, coef)

    def vote(p):
        return t.vote(c.mix(parts, p))

    base = vote(rows["independent"])
    raw = vote(r)
    pred = contrasts(x, base, raw)
    pred.update(
        direct=guard(g.general(x.x), base, t.vote(ref)),
        recent=vote(rows["recent"]),
        none=vote(rows["none"]),
    )
    info = {
        "changes": [
            int((pred[key] != base).sum())
            for key in ("dynamic", "memory", "strict", "opposite")
        ]
    }
    result = c.report(x, pred, err, info)
    assert result["groups"]["independent"][0][3] == 0
    return result


def batch(seed):
    model = c.fit(seed)
    return [0, [trial(seed + 100 * k, k, model) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
