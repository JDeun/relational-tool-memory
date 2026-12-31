"""Share an observation transform under exchange of the two requested timestamps."""

import json
from functools import partial

import rtm_repair_memodaydory_dewstonejay as u
import torch

SEEDS = range(270301001, 270301009)
PERM = [0, 1, 3, 2, 5, 4, 6]
BITS = [0, 2, 1, 3]


def shared(x, p, weights, early):
    p = p.contiguous()
    return (
        u.net(x, p, weights, early) + u.net(x, p[..., PERM], weights, early)[..., BITS]
    ) * 0.5


def external(x, p, weights):
    # Evaluate two independent orders, then undo the transposition in change labels.
    return 0.5 * (
        u.outside(x, p, weights) + u.outside(x, p[..., PERM], weights)[..., BITS]
    )


def narrow(init):
    w, v, o = init
    return w[:, :12], v[:, :12], o[:12]


def read(known, gm, base, order, weights, forward, external, *, plain):
    pred = u.read(known, gm, base, order, weights, forward, external)
    x, p = u.features(known, gm)
    for name, i in (("plain", 0), ("plain_late", 1)):
        pred[name] = u.distribution(u.predict(x, p, plain[i], i == 0), known[2])
    return pred


def batch(seed, idx):
    params, data = u.teach(seed)
    init = u.start(seed)
    weights = [u.fit(data, narrow(init), early, shared) for early in (True, False)]
    base = [u.fit(data, init, early) for early in (True, False)]
    return [
        u.trial(
            seed,
            k,
            u.KINDS[(idx + k) % 4],
            params,
            weights,
            forward=shared,
            external=external,
            reader=partial(read, plain=base),
        )
        for k in range(8)
    ]


def study(seeds):
    return {
        "version": u.a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(s, idx) for idx, s in enumerate(seeds)],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
