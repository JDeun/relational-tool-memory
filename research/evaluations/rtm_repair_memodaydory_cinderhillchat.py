"""Block losses on the general rule without observing which requests use it."""

import json

import numpy as np
import rtm_repair_memodaydory_marshplainfalcon as z
from rtm_repair_memodaydory_marshplainfalcon import a, b
from rtm_repair_memodaydory_mistfordfinch import g

SEEDS = range(165901001, 165901005)


def guard(y, base, general):
    return np.where(base == general, base, y)


def direct(y, base, general):
    result = y.copy()
    indices = np.flatnonzero(base == general)
    result[indices] = general[indices]
    return result


def trial(seed, k, model, n=2048):
    x, raw, err, params = z.generate(seed, k, model, n)
    general = g.general(x.x)
    base = raw["flat"]
    candidate = guard(raw["memory"], base, general)
    ref = direct(raw["direct"], base, general)
    np.testing.assert_array_equal(candidate, ref)
    assert np.all((base != general) | (candidate == general))
    pred = {
        "memory": candidate,
        "direct": ref,
        "flat": base,
        "plain": raw["memory"],
        "recent": raw["recent"],
        "protected": guard(raw["recent"], base, general),
        "positive": raw["positive"],
        "general": general,
    }
    out = x.evaluate(
        pred,
        error=err,
        params=params,
        tied=int((base == general).sum()),
        conflict=int((candidate != raw["memory"]).sum()),
        changed=int((candidate != base).sum()),
    )
    assert out["groups"]["flat"][0][3] == 0
    return out


def batch(seed):
    model = b.fit(seed)
    return [0, [trial(seed + 100 * k, k, model) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
