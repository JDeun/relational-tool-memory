"""R3008–3015. Freeze the common trust estimate and learn a within-cell residual."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_neutral_cells as prior
import torch

study = prior.study
prev = study.prev
signed = study.partial.wait.route.costs.signed
COLUMNS = ("sameLate", "ownLate", "commonLate", "keep", "withhold")


def centered(features, cell, w):
    x, z, early, d, residual = features
    anchor = np.where(early, (x @ w).clip(0, 1), 0.0)
    delta = z - cell[prior.cells(x)]
    assert not delta[..., 5, :].any()
    return x, delta, d, residual + anchor * d, anchor, early


def train(features, held, cell, w):
    ids = [i for i in range(5) if i != held]
    assert len(ids) == 4
    stats = []
    for i in ids:
        x, z, d, residual, _, _ = centered(features[i], cell, w)
        stats.append(signed.moments(x, z, d, residual, prev.old.W))
    g, r = [np.sum(q, axis=0) for q in zip(*stats, strict=True)]
    solved = [signed.solve(m, v) for m, v in zip(g, r, strict=True)]
    theta, rho, errors = zip(*solved, strict=True)
    theta = np.stack(theta)
    assert not theta[-1].any()
    theta[-1] = theta[0]
    return {
        "trained": [prev.TRIALS[i] for i in ids],
        "rho": rho,
        "errors": errors,
        "theta": theta.tolist(),
    }


def apply(x, z, anchor, early, theta):
    coeff = np.einsum("hspmi,mij->hspmj", z, theta)
    add = np.einsum("hspmj,hsptj->hspmt", coeff, x)
    a = np.where(early[:, :, :, None], (anchor[:, :, :, None] + add).clip(0, 1), 0.0)
    np.testing.assert_array_equal(a[:, :, :, 5], anchor)
    return a


def evaluate(row, features, cell, w, theta):
    original, b, y, masks, steps, flips = row[0][1]
    x, z, _, _, anchor, early = centered(features, cell, w)
    a = apply(x, z, anchor, early, theta)
    base = b[:, None, :, None]
    same = original[:, :, :, :1]
    fixed = same + anchor[:, :, :, None] * (base - same)
    common = np.broadcast_to(fixed, original.shape)
    first = same + a * (base - same)
    own = original + a * (base - original)
    np.testing.assert_array_equal(own - first, original - same)
    np.testing.assert_array_equal(first[:, :, :, 5], fixed[:, :, :, 0])
    checks = []
    p = np.stack([first, own, common, original], -2)
    for t in range(2):
        v = np.concatenate([p[:, t], a[:, t, ..., None, :]], axis=-2)
        v = v.transpose(0, 1, 4, 2, 3).reshape(256, 9, 64, -1)
        count, err = prev.prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    target = y[:, None, None, None, None, :]
    gain = (base[..., None, :] - target) ** 2 - (p - target) ** 2
    scores = np.einsum(
        "hspmkt,p->hsmkt", np.concatenate((gain, a[..., None, :]), -2), prev.old.W
    )
    return (np.einsum("hsmkt,lht->hslmk", scores, masks), masks.sum(-1)), checks


def sources(lock):
    docs = []
    for run in ("3007-neutral-cells", "3000-neutral"):
        path = prev.ROOT / f"rtm-autoresearch-{run}.json"
        assert prev.fit.model.sha(path) == lock
        doc = json.loads(path.read_text())
        docs.append(doc)
        lock = doc["source"]
    return docs


def report(lock):
    src, ref = sources(lock)
    data, features = prior.materials()
    fits = {}
    scores = []
    for i, n in enumerate(prev.TRIALS):
        cell = np.array(src["fits"][str(n)]["cell"])
        base = ref["fits"][str(n)]
        w = np.array(base["weights"]["common"]["theta"])[0]
        doc = train(features, i, cell, w)
        assert doc["trained"] == base["trained"] == src["fits"][str(n)]["trained"]
        assert n not in doc["trained"]
        s, doc["checks"] = evaluate(
            data[i], features[i], cell, w, np.array(doc["theta"])
        )
        scores.append(s)
        fits[n] = doc
        print("held", n, file=sys.stderr, flush=True)
    rows = {}
    for key, parent, count, by, m in study.partial.aggregate(scores, ref):
        baseline = np.array(parent["byTrial"])
        np.testing.assert_allclose(by[:, :, 3], baseline[:, :6, 0], atol=1e-13, rtol=0)
        np.testing.assert_allclose(by[:, 5, 0], baseline[:, 6, 1], atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            by[:, :, 1] - by[:, :, 0],
            baseline[:, :6, 3] - baseline[:, :1, 3],
            atol=1e-13,
            rtol=0,
        )
        rows[key] = {
            "counts": count.tolist(),
            "byTrial": by.tolist(),
            "means": dict(zip(prev.MODELS, m.tolist(), strict=True)),
        }
    return {
        "run": 3015,
        "source": lock,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "models": prev.MODELS,
        "fits": fits,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
