"""Revise one report without dropping the transitions following it."""

import json

import numpy as np
import rtm_repair_memodaydory_saffronknot as e

h, f, d, c = e.h, e.f, e.d, e.c
SEEDS = range(88701001, 88701009)


def row(r, j, value):
    z = r.z.copy()
    z[j] = value
    return r._replace(z=z)


def suffix(x):
    mat = np.eye(81)
    for v in x:
        mat = (mat * 31 / 32 + mat.sum(1, keepdims=True) / (32 * 81)) * v
        mat /= mat.max()
    return mat


def assess(rng, m, k, a, b):
    r, g, _ = e.ledger(rng, a, b)
    ids = np.flatnonzero(r.z)
    j = ids[-1] if len(ids) else len(g) - 1
    y = r.z[j]
    v, obs = e.draw(rng, 128, b)
    query = e.log(rng, v)

    def forecast(w):
        return e.predict(m, k, query, obs, {"one": w})["one"]

    true = e.likelihood(m, k, r, g)
    base = h.change(true[:j])
    if j:
        base = 31 * base / 32 + h.START / 32
    mat = suffix(true[j + 1 :])
    err = 0.0
    kept = {}
    scores = {}
    for name, sign in (
        ("wrong", -y),
        ("cancel", c.CANCEL),
        ("final", y),
        ("cancel", c.CANCEL),
        ("wrong", -y),
        ("final", y),
        ("miss", 0),
    ):
        z = row(r, j, sign if y else 0)
        values = e.likelihood(m, k, z, g)
        assert np.array_equal(np.delete(true, j, 0), np.delete(values, j, 0))
        w = h.change(values)
        sw = h.unit((base * values[j]) @ mat)
        pred = forecast(w)
        approx = forecast(sw)
        err = max(err, abs(w - sw).max(), abs(pred - approx).max())
        _, side, read = c.query(v, v.task)

        def answer(x, side=side, read=read):
            return c.infer(c.take(x, v.task), side, read)

        assert np.array_equal(answer(pred), answer(approx))
        snap = tuple(t.tobytes() for t in (values, w, pred, answer(pred)))
        if name in kept:
            assert kept[name] == snap
        kept[name] = snap
        scores[name] = pred
        if name == "wrong":
            prior = w, values[j]
        if name == "final":
            final = w
    assert err < 1e-11
    naive = h.unit(prior[0] * true[j] / prior[1])
    scores["ratio"] = forecast(naive)

    def changes(key, ref):
        return int(
            (
                (c.take(scores[key], v.task) >= 0) != (c.take(scores[ref], v.task) >= 0)
            ).sum()
        )

    return {
        "error": float(err),
        "naive": float(abs(naive - final).max()),
        "shift": float(abs(prior[0] - final).sum() / 2),
        "counts": [
            int(y != 0),
            int(j < 47),
            changes("wrong", "final"),
            changes("cancel", "miss"),
            changes("ratio", "final"),
        ],
        "scores": h.grade(v, scores, "wrong"),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = e.train(rng)
    k = f.kernel(rho)
    links = f.links(rng)
    return [assess(rng, m, k, links[i], links[j]) for i, j in h.PATHS]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
