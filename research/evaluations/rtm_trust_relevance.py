"""R1273. Compare dependent and independent timing hypotheses online."""

import numpy as np
import rtm_trust_adjacency as old
import torch

carry, b, seal = old.carry, old.b, old.seal
LOCK = "6ebd9691ce9c0589a7306425e2c3d13e3a454a0e10ae9d83cfd601c2af864e55"
PATH = carry.root / "rtm-autoresearch-1273-relevance.json.gz"


def sigmoid(a):
    return np.exp(-np.logaddexp(0.0, -a))


def calculate(q, order, mode):
    assert mode in ("learn", "relax", "fixed")
    assert sorted(order) == list(range(len(q))) and 0 < q.min() and q.max() < 1
    weights = np.zeros_like(q, dtype=float)
    trust = np.empty((len(q), 2))
    odds = 0.0
    p = 0.5
    for step, i in enumerate(order):
        x = q[i]
        prior = sigmoid(odds)
        denom = p * x + (1 - p) * (1 - x)
        conditional = p * x / denom
        # Never feed successive prefixes back as independent observations.
        log = odds + np.log(2 * denom)
        posterior = sigmoid(log)
        weights[i] = conditional * posterior + x * (1 - posterior)
        marginal = prior * p + (1 - prior) * 0.5
        direct = marginal * x / (marginal * x + (1 - marginal) * (1 - x))
        assert abs(weights[i] - direct).max() < 1e-12
        trust[step] = prior, posterior[-1]
        p = 15 * conditional[-1] / 16 + 1 / 32
        if mode == "learn":
            odds = log[-1]
        if mode == "relax":
            r = 15 * posterior[-1] / 16 + 1 / 32
            odds = np.log(r) - np.log1p(-r)
    return weights, trust


def inputs():
    parent = b.fresh.read(old.PATH)
    assert carry.digest(parent) == LOCK
    data = old.inputs()
    assert parent["source"] == old.LOCK
    return parent, data


def build(parent, data):
    _, _, raw, arms, q = data
    out = {}
    for label, schedules in parent["orders"].items():
        for mode in ("learn", "relax", "fixed"):
            pairs = [calculate(q, order, mode) for order in schedules]
            a, r = map(np.stack, zip(*pairs, strict=True))
            assert a.shape == (32, 256, 64) and r.shape == (32, 256, 2)
            seq = a.reshape(32, 8, 32, 64)
            stats = {"avg": seq.mean(0).tolist(), "second": (seq**2).mean(0).tolist()}
            hashes = {}
            for k, z in raw.items():
                endpoint = old.endpoints(arms, k)
                moments = old.predictions(stats, z, endpoint)
                pred = z + seq * (endpoint - z)
                np.testing.assert_allclose(
                    moments[..., 0], pred.mean(0), atol=1e-12, rtol=0
                )
                np.testing.assert_allclose(
                    moments[..., 1], (pred**2).mean(0), atol=1e-12, rtol=0
                )
                hashes[k] = carry.digest(moments.tolist())
            out[label + "_" + mode] = stats | {
                "hashes": hashes,
                "meanPrior": r[..., 0].mean(1).tolist(),
                "final": r[:, -1, 1].tolist(),
                "meanPosterior": r[..., 1].mean(1).tolist(),
            }
    return {"run": 1273, "source": LOCK, "rows": out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = build(*inputs())
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(carry.digest(doc))
