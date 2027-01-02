"""R1283. Defer cross-history reuse until earlier evidence supports it."""

import numpy as np
import rtm_trust_relevance as previous
import torch

old, b, carry, seal = previous.old, previous.b, previous.carry, previous.seal
LOCK = "e24ccaf40b04a15f43636b8abd0d1efe96165988f0e5bdc8ce92b94f3cc0f263"
PATH = carry.root / "rtm-autoresearch-1283-defer.json.gz"
MODES = ("strict", "hysteresis", "smooth")


def decide(prior, mode):
    assert mode in MODES and np.all((0 <= prior) & (prior <= 1))
    if mode == "smooth":
        return np.maximum(0, 2 * prior - 1)
    enter = prior >= 20 / 21
    if mode == "strict":
        return enter.astype(float)
    state = False
    out = []
    for i, p in enumerate(prior):
        state = enter[i] or (state and p > 0.5)
        out.append(state)
    return np.array(out, float)


def apply(q, order, mode, beliefs):
    # beliefs are in visit order. q is in original environment order.
    r = decide(beliefs, mode)
    assert len(r) == len(order) == len(q)
    active = r > 0
    events = np.diff(np.r_[0, active.astype(int)])
    count = int((events == 1).sum())
    transitions = {
        "fraction": float(active.mean()),
        "mean": float(r.mean()),
        "first": int(np.argmax(active) + 1) if count else None,
        "exits": int((events == -1).sum()),
        "reentries": max(0, count - 1),
    }
    p = 0.5
    result = np.empty_like(q)
    for j, i in enumerate(order):
        v = q[i]
        prior = r[j] * p + (1 - r[j]) / 2
        result[i] = prior * v / (prior * v + (1 - prior) * (1 - v))
        last = p * v[-1] / (p * v[-1] + (1 - p) * (1 - v[-1]))
        p = 15 / 16 * last + 1 / 32
    if mode != "smooth":
        expected = carry.weights(q, order, 1 / 16)
        np.testing.assert_allclose(
            result[order],
            np.where(active[:, None], expected[order], q[order]),
            rtol=0,
            atol=1e-12,
        )
    return result, transitions


def inputs():
    doc = b.fresh.read(previous.PATH)
    base, data = previous.inputs()
    assert carry.digest(doc) == LOCK and doc["source"] == previous.LOCK
    return base, doc, data


def build(base, data):
    _, _, raw, arms, q = data
    rows = {}
    for key, orders in base["orders"].items():
        beliefs = [previous.calculate(q, o, "learn")[1][:, 0] for o in orders]
        for mode in MODES:
            pairs = [apply(q, o, mode, r) for o, r in zip(orders, beliefs, strict=True)]
            seq = np.stack([v[0] for v in pairs]).reshape(32, 8, 32, 64)
            stats = {"avg": seq.mean(0).tolist(), "second": (seq**2).mean(0).tolist()}
            hashes = {}
            for k, z in raw.items():
                alt = old.endpoints(arms, k)
                pair = old.predictions(stats, z, alt)
                point = z + seq * (alt - z)
                np.testing.assert_allclose(
                    pair[..., 0], point.mean(0), atol=1e-12, rtol=0
                )
                np.testing.assert_allclose(
                    pair[..., 1], (point**2).mean(0), atol=1e-12, rtol=0
                )
                hashes[k] = carry.digest(pair.tolist())
            rows[key + "_" + mode] = stats | {
                "hashes": hashes,
                "events": [v[1] for v in pairs],
            }
    return {"run": 1283, "source": LOCK, "rows": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    base, _, data = inputs()
    doc = build(base, data)
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(carry.digest(doc))
