"""Within-history re-selection gains across equally certified policies."""

import json

from rtm_repair_memodaydory_cedarcliffauk import (
    a,
    m,
    services,
)
from rtm_repair_memodaydory_cedarcliffauk import (
    run as paired,
)
from rtm_repair_memodaydory_cedarcliffauk import (
    train as prior,
)

SEEDS = range(319301001, 319301009)
KEYS = ("memory", "blind", "nostore", "posterior", "interact", "directmlp", "greedy")


def train(first, coef, n=8):
    return prior(first, coef, n)


def gain(section, previous, policy):
    key = ("zero", "other")[previous]
    u = section["scores"][policy][2] - section["scores"][key][2]
    v = section["diag"]["brier_" + key] - section["diag"]["brier_" + policy]
    return [u, v]


def run(seed, k, kind, interrupt, coef, flips, models):
    z = paired(seed, k, kind, interrupt, coef, flips, models)
    z["gain"] = {key: gain(z["window"], z["previous"][key], key) for key in KEYS}
    for key in KEYS:
        if z["previous"][key] == z["choices"][key]:
            assert z["gain"][key] == [0, 0]
    assert (
        z["gain"]["memory"][0]
        == z["window"]["scores"]["memory"][2] - z["window"]["scores"]["hold"][2]
    )
    return z


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])

    def batch(start):
        return [
            run(seed, k, kind, inter, fit[1], flips, models)
            for seed, k, kind, inter, flips in services(start)
        ]

    dev = batch(first + 80000)
    test = batch(first)
    return {
        "version": a.version(),
        "dev": [z["window"] for z in dev],
        "batches": [test[j : j + 8] for j in range(0, 64, 8)],
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "ranker": {k: w.tolist() for k, w in models["coef"].items()},
        "weights": {k: models[k].tolist() for k in ("memory", "neural")},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
