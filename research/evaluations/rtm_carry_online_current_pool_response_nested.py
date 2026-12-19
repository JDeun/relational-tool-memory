"""R3023–3030. Fit the second read on out-of-fold MLP6 residuals only."""

import itertools
import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_extra as extra
import torch

first, prev = extra.first, extra.prev


def common_stats(features):
    x, _, _, d, r = features
    h, s, p, t = np.nonzero(d)
    w = np.sqrt(prev.old.W[p])
    mat = x[h, s, p, t] * (d[h, s, p, t] * w)[:, None]
    return mat.T @ mat, mat.T @ (-r[h, s, p, t] * w)


def pooled(rows):
    return tuple(np.sum(q, axis=0) for q in zip(*rows, strict=True))


def base_fit(features, stats, ids):
    assert len(ids) == len(set(ids)) in (3, 4)
    groups = [(first.prior.cells(features[i][0]), features[i][1]) for i in ids]
    _, cell, count = first.prior.fit(groups, prev.old.W)
    w, rho, err = first.study.solve(*pooled([stats[i] for i in ids]))
    blocks = []
    for i in ids:
        x, z, d, r, _, _ = first.centered(features[i], cell, w)
        blocks.append(
            first.signed.moments(
                x, z[..., extra.BASE : extra.BASE + 1, :], d, r, prev.old.W
            )
        )
    g, h = pooled(blocks)
    initial, reg, error = first.signed.solve(g[0], h[0])
    return {
        "trained": [prev.TRIALS[i] for i in ids],
        "cell": cell.tolist(),
        "counts": count.tolist(),
        "w": w.tolist(),
        "initial": initial.tolist(),
        "rho": [rho, reg],
        "errors": [err, error],
    }


def args(fit):
    return tuple(np.asarray(fit[k]) for k in ("cell", "w", "initial"))


def inner_ids(held, i):
    assert i != held and min(i, held) >= 0 and max(i, held) < 5
    return tuple(j for j in range(5) if j not in (held, i))


def second_fit(features, held, models):
    train = [i for i in range(5) if i != held]
    rows = []
    inner = {}
    for i in train:
        ids = inner_ids(held, i)
        fit = models[ids]
        assert fit["trained"] == [prev.TRIALS[j] for j in ids]
        inner[prev.TRIALS[i]] = fit["trained"]
        x, z, d, r, _, _ = extra.stage(features[i], *args(fit))
        rows.append(first.signed.moments(x, z, d, r, prev.old.W))
    g, r = pooled(rows)
    solved = [first.signed.solve(a, b) for a, b in zip(g, r, strict=True)]
    theta, rho, errors = zip(*solved, strict=True)
    theta = np.stack(theta)
    assert not theta[-1].any()
    theta[-1] = theta[0]
    return {
        "trained": [prev.TRIALS[j] for j in train],
        "inner": inner,
        "rho": rho,
        "errors": errors,
        "theta": theta.tolist(),
    }


def report(lock):
    path = prev.ROOT / "rtm-autoresearch-3022-extra.json"
    assert prev.fit.model.sha(path) == lock
    source = json.loads(path.read_text())
    path = prev.ROOT / "rtm-autoresearch-3015-centered.json"
    assert prev.fit.model.sha(path) == source["source"]
    parent = json.loads(path.read_text())
    src, ref = first.sources(parent["source"])
    data, features = first.prior.materials()
    stats = [common_stats(v) for v in features]
    triples = {
        ids: base_fit(features, stats, ids)
        for ids in itertools.combinations(range(5), 3)
    }
    scores = []
    fits = {}
    for i, n in enumerate(prev.TRIALS):
        ids = [j for j in range(5) if i != j]
        base = base_fit(features, stats, ids)
        cell, w, initial = args(base)
        np.testing.assert_array_equal(cell, src["fits"][str(n)]["cell"])
        np.testing.assert_allclose(
            w, ref["fits"][str(n)]["weights"]["common"]["theta"][0], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            initial, parent["fits"][str(n)]["theta"][extra.BASE], atol=1e-12, rtol=0
        )
        doc = second_fit(features, i, triples)
        assert (
            n not in doc["trained"]
            and doc["trained"] == base["trained"] == source["fits"][str(n)]["trained"]
        )
        s, doc["checks"] = extra.evaluate(
            data[i], features[i], cell, w, initial, np.array(doc["theta"])
        )
        fits[n] = doc
        scores.append(s)
        print("held", n, file=sys.stderr, flush=True)
    assert sum(len(j["inner"]) for j in fits.values()) == 20
    rows = {}
    for key, old, count, by, m in first.study.partial.aggregate(scores, source):
        baseline = np.array(old["byTrial"])
        np.testing.assert_allclose(by[:, -1], baseline[:, -1], atol=1e-13, rtol=0)
        rows[key] = {
            "counts": count.tolist(),
            "byTrial": by.tolist(),
            "means": dict(zip(extra.NAMES, m.tolist(), strict=True)),
        }
    return {
        "run": 3030,
        "source": lock,
        "columns": extra.COLUMNS,
        "trials": prev.TRIALS,
        "models": extra.NAMES,
        "innerModels": list(triples.values()),
        "fits": fits,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
