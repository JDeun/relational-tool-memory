"""R1206. Replay only selected signed responses and seal all forecasts."""

from copy import deepcopy

import numpy as np
import rtm_age_score as age
import rtm_trust_more as more
import rtm_trust_price as price
import torch

policy, b, digest, root = price.policy, more.b, more.digest, more.root
PATH = root / "rtm-autoresearch-1206-forecasts.json.gz"
PRICES = "21c1a1c14c2598bae78f0925dd9d0c8325add74a1447514a26ec1421438aea7b"
EXTRA = "3a6de507cf52782ce2297abde1c9cce2c126565395fa4a29bd038283f82099f0"


def lookup(weights, scope, cache, original):
    src, _, _ = more.opp.checks.causes.primary(weights, scope, blind=True)
    assert set(src.visible) == set(original) | set(map(int, cache))
    assert len(cache) == 24 and len(src.visible) == 32 and src.call is None
    for k, packets in cache.items():
        scope["rows"][int(k)]["degraded"] = packets

    def read(t):
        return int(more.opp.checks.read(src, t, "degraded"))

    return read


def verify(a, c):
    k = 64
    for i, j, x, y in zip(
        a["steps"], c["steps"], a["replies"], c["replies"], strict=True
    ):
        assert i == j
        if x != y:
            k = i
            break
    np.testing.assert_allclose(a["joint"][:k], c["joint"][:k], rtol=0, atol=1e-12)
    return k


def prepare(scorer=None, additional=None):
    doc = b.fresh.read(price.PATH)
    extra = b.fresh.read(more.PATH)
    assert digest(doc) == PRICES and digest(extra) == EXTRA
    prices = {k: np.asarray(v) for k, v in doc["prices"].items()}
    methods = policy.POLICIES
    if additional is not None:
        assert not prices.keys() & additional.keys()
        methods += tuple(additional)
        prices.update({k: np.asarray(v) for k, v in additional.items()})
    entries, key = more.trial.load()
    assert key == extra["source"] == more.SOURCE
    rates, trained = price.base.learn()
    assert trained == doc["training"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    ref = age.frozen()["pairs"][..., 3, :, :, :].reshape(128, 64, 4, 2)
    records = [None] * 128
    for i, v in enumerate(more.trial.versions):
        entry = entries[str(v)]
        block, lane = divmod(i, 8)
        side, family = divmod(lane, 4)
        with more.trial.rep.active(v):
            for j, (g, args, ledger) in enumerate(
                price.paths(weights, entry, family, 1)
            ):
                idx = ((block * 4 + family) * 8 + j) * 2 + side
                assert records[idx] is None
                scope = deepcopy(entry["data"]["groups"]["795"][g])
                read = lookup(weights, scope, extra["records"][str(v)][str(g)], ledger)
                records[idx] = {}
                for name in methods:
                    calls = []

                    def get(t, log=calls, fetch=read):
                        assert not log or log[-1] < t
                        log.append(t)
                        return fetch(t)

                    used, z, _ = policy.trace(
                        *args, rates[3], set(ledger), get, name, prices, extra=scorer
                    )
                    assert list(used) == calls
                    if name == "original":
                        assert used == ledger
                        np.testing.assert_allclose(z, ref[idx], rtol=0, atol=1e-10)
                    records[idx][name] = {
                        "steps": calls,
                        "replies": list(used.values()),
                        "joint": z.tolist(),
                    }
        print(v, flush=True)
    cuts = {
        k: [
            verify(a[k], c[k]) for a, c in zip(records[::2], records[1::2], strict=True)
        ]
        for k in methods
    }
    return {
        "run": 1206,
        "prices": PRICES,
        "extra": EXTRA,
        "source": key,
        "paths": records,
        "firstDifference": cuts,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    raw = prepare()
    b.fresh.write(PATH, raw)
    print(digest(raw))
