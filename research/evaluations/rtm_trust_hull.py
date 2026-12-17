"""R1287. Sharp shared probability-mixture ceilings before evaluating any labels."""

from itertools import combinations

import numpy as np
import rtm_trust_approx as study
import torch

b, seal, digest = study.b, study.seal, study.digest
LOCK = "89c28a7b4e7f61d9f29548b0b7cfe7c85338913799d1724497a1c3f1622b2752"
PATH = study.carry.root / "rtm-autoresearch-1287-hull.json.gz"


def maximize(p, q, y):
    assert p.shape == q.shape and len(p) == 4 and y in (0, 1)
    assert np.all((0 <= p) & (p <= 1) & (0 <= q) & (q <= 1))
    base = (q - y) ** 2 - (p - y) ** 2
    index = np.argmax(base, axis=0)
    best = base.max(axis=0)
    weights = np.moveaxis(np.eye(4)[index], -1, 0)
    for i, j in combinations(range(4), 2):
        dp, dq = p[j] - p[i], q[j] - q[i]
        a = dq**2 - dp**2
        slope = 2 * ((q[i] - y) * dq - (p[i] - y) * dp)
        inside = (a < 0) & (slope > 0) & (slope < -2 * a)
        t = np.divide(-slope, 2 * a, out=np.zeros_like(best), where=inside)
        current = base[i] + t * (slope + t * a)
        improve = inside & (current > best)
        best = np.where(improve, current, best)
        weights[:, improve] = 0
        weights[i, improve] = 1 - t[improve]
        weights[j, improve] = t[improve]
    assert weights.min() >= 0 and np.max((weights > 0).sum(0)) <= 2
    np.testing.assert_allclose(weights.sum(0), 1, atol=1e-15, rtol=0)
    ph, qh = (weights * p).sum(0), (weights * q).sum(0)
    np.testing.assert_allclose(best, (qh - y) ** 2 - (ph - y) ** 2, atol=1e-14, rtol=0)
    return best, weights


def inputs():
    doc = b.fresh.read(study.PATH)
    assert digest(doc) == LOCK
    items, x, stats = study.inputs()
    assert doc["orders"] == study.parent.LOCK and doc["source"] == study.mix.bounds.LOCK
    return items, x, stats, doc


def prepare(data):
    items, x, stats, doc = data
    valid = np.array([e["matched"] for e in items], bool)
    assert valid.shape == (8, 32) and (valid.sum(1) == 16).all()
    d = np.array(doc["D"])
    off = seal.panel.forecast(x, np.zeros(x.shape[:-1]))
    offd = study.mix.forecast(d, np.zeros(x.shape[:-1]))

    def corners(s):
        return np.stack(
            (seal.panel.forecast(x, s), study.mix.forecast(d, s), off, offd)
        )

    out = {}
    for m, rows in doc["outputs"].items():
        actual, proof = seal.verify(
            m, b.fresh.read(seal.raw(1044, m)), seal.raw(1041, m)
        )
        assert proof["valid"]
        p = corners(actual["residual"])
        out[m] = {}
        for mode, r in rows.items():
            q = corners(np.asarray(r["signal"]))
            for k in study.KEYS[1:]:
                pred = study.old.predictions(stats[k], q[0], q[1])
                assert digest(pred.tolist()) == r["hashes"][k]
            limits, w = map(
                np.stack, zip(*(maximize(p, q, y) for y in (0, 1)), strict=True)
            )
            assert limits.min() >= 0
            upper = [
                float(limits.max(0)[sl][valid[sl]].mean())
                for sl in (slice(4), slice(4, None))
            ]
            assert np.array(upper).min() >= 0
            for v in r["upper"].values():
                assert np.all(np.asarray(upper) + 1e-12 >= v)
            out[m][mode] = {
                "weights": digest(w.tolist()),
                "upper": upper,
                "limits": limits.tolist(),
            }
    return {"run": 1287, "source": LOCK, "outputs": out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare(inputs())
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc))
    for k, v in doc["outputs"].items():
        print(k, {n: r["upper"] for n, r in v.items()})
