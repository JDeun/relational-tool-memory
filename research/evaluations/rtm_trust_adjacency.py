"""R1270. Exclude related histories and break temporal adjacency."""

import numpy as np
import rtm_trust_carry_score as prev
import torch

carry, seal, b = prev.study, prev.seal, prev.b
LOCK = "72680346653aa0f8f8c40a3513438523af9ff2f1ff837875aa0484bf5cc55cca"
PATH = carry.root / "rtm-autoresearch-1270-adjacency.json.gz"


def shuffled():
    out = []
    for seed in range(127001, 127017):
        order = np.random.default_rng(seed).permutation(256)
        out.extend([order, order[::-1]])
    return np.array(out)


def make_weights(q, order, groups, mode):
    assert mode in ("all", "same", "other", "reset")
    assert sorted(order) == list(range(len(q))) and groups.shape == (len(q),)
    if mode in ("reset", "all"):
        return carry.weights(q, order, 1 if mode == "reset" else 1 / 16)
    x = np.log(q) - np.log1p(-q)
    # Four chains, each predicts for one recipient family.
    prior = np.zeros(groups.max() + 1)
    result = np.empty_like(q)
    for i in order:
        g = groups[i]
        result[i] = np.exp(-np.logaddexp(0.0, -prior[g] - x[i]))
        last = np.exp(-np.logaddexp(0.0, -prior - x[i, -1]))
        prob = last * 15 / 16 + 1 / 32
        take = np.arange(len(prior)) == g
        if mode == "other":
            take = ~take
        prior[take] = np.log(prob[take]) - np.log1p(-prob[take])
    return result


def predictions(stats, base, alternative):
    d = alternative - base
    w = np.array(stats["avg"])
    w2 = np.array(stats["second"])
    return np.stack([base + w * d, base**2 + 2 * base * w * d + w2 * d**2], axis=-1)


def endpoints(templates, k):
    return templates["D" if k == "off" else "D_" + k]


def inputs():
    prevdoc = b.fresh.read(carry.PATH)
    assert carry.digest(prevdoc) == LOCK
    items, start, templates, q = carry.sources()
    assert prevdoc["source"] == carry.SOURCE
    return prevdoc, items, start, templates, q


def prepare(prevdoc, items, start, templates, q):
    versions = [item["version"] for item in items]
    parsers = [seal.panel.fresh.FAMILIES[v] for v in versions]
    assert len(set(parsers)) == 4 and parsers[:4] == parsers[4:]
    family = np.repeat([parsers.index(p) for p in parsers], 32)
    orders = {"block": carry.orders(), "random": shuffled()}
    assert prevdoc["orders"] == orders["block"].tolist()
    result = {}
    for key, schedules in orders.items():
        for mode in ("all", "same", "other", "reset"):
            seq = np.array(
                [make_weights(q, order, family, mode) for order in schedules]
            ).reshape(32, 8, 32, 64)
            avg, second = seq.mean(0), (seq**2).mean(0)
            stats = {"avg": avg.tolist(), "second": second.tolist()}
            hashes = {}
            for k, z in start.items():
                alt = endpoints(templates, k)
                pair = predictions(stats, z, alt)
                raw = z + (alt - z) * seq
                np.testing.assert_allclose(
                    pair[..., 0], raw.mean(0), rtol=0, atol=1e-12
                )
                np.testing.assert_allclose(
                    pair[..., 1], (raw**2).mean(0), rtol=0, atol=1e-12
                )
                if mode == "reset" or (key == "block" and mode == "all"):
                    row = prevdoc["rows"]["reset" if mode == "reset" else "partial"]
                    np.testing.assert_allclose(
                        pair, row["outputs"][k], atol=1e-12, rtol=0
                    )
                hashes[k] = carry.digest(pair.tolist())
            result[key + "_" + mode] = stats | {"hashes": hashes}
    return {
        "run": 1270,
        "source": LOCK,
        "orders": {k: v.tolist() for k, v in orders.items()},
        "groups": family.tolist(),
        "rows": result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    data = prepare(*inputs())
    b.fresh.write(PATH, data)
    assert b.fresh.read(PATH) == data
    print(carry.digest(data))
