"""R3059–3066. Refit the same nested readout on each backbone and its linearization."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_early_score as port
import torch

prev, extra, first = port.prev, port.extra, port.first
proj = port.prior.study.proj
nested = proj.nested
COLUMNS = ("return", "fourth", "firstThree")


def fit_cells(groups):
    # The old routine accepts six readers at a time. Use two groups of four.
    parts = []
    for start in (0, 4):
        padded = [
            (
                l,
                np.pad(
                    z[..., start : start + 4, :],
                    ((0, 0), (0, 0), (0, 0), (0, 2), (0, 0)),
                ),
            )
            for l, z in groups
        ]
        parts.append(first.prior.fit(padded, prev.old.W)[1][:, :4])
    return np.concatenate(parts, axis=1)


def project(parts):
    # Preserve the projection convention, including the MLP6 and zero controls.
    projections = []
    for start in (0, 4):
        groups = []
        for _, mlp, d, _, b in parts:
            z = np.zeros((*mlp.shape[:-1], 6, 4))
            z[..., extra.BASE, :] = mlp
            z[..., [0, 1, 2, 4], :] = b[..., start : start + 4, :]
            groups.append((z, d))
        projections.append(proj.project(groups))
    return {
        k: np.concatenate(
            [
                np.take(p[k], [0, 1, 2, 4], axis=1 if k == "matrix" else 0)
                for p in projections
            ],
            axis=1 if k == "matrix" else 0,
        ).tolist()
        for k in ("matrix", "energy", "ratio", "zero", "orthogonality")
    }


def remove(mlp, b, projection):
    resid = b - np.einsum("...i,imj->...mj", mlp, np.asarray(projection["matrix"]))
    resid[..., np.array(projection["zero"]), :] = 0.0
    return resid


def train(features, signal, held, models):
    ids = [j for j in range(5) if j != held]
    assert len(ids) == 4
    groups = {i: (first.prior.cells(features[i][0]), signal[i]) for i in ids}
    parts = []
    inner = {}
    for i in ids:
        subset = nested.inner_ids(held, i)
        key = tuple(prev.TRIALS[j] for j in subset)
        model = models[key]
        assert tuple(model["trained"]) == key and held not in subset and i not in subset
        cell = fit_cells([groups[j] for j in subset])
        np.testing.assert_allclose(
            cell[:, 0], np.array(model["cell"])[:, 0], rtol=0, atol=1e-13
        )
        x, z, d, r, _, _ = extra.stage(features[i], *nested.args(model))
        labels, raw = groups[i]
        b = raw - cell[labels]
        np.testing.assert_allclose(b[..., 0, :], z[..., 0, :], atol=1e-13, rtol=0)
        parts.append((x, z[..., extra.BASE, :], d, r, b))
        inner[prev.TRIALS[i]] = key
    projection = project(parts)
    blocks = [
        first.signed.moments(x, remove(mlp, b, projection), d, r, prev.old.W)
        for x, mlp, d, r, b in parts
    ]
    g, r = nested.pooled(blocks)
    solved = [first.signed.solve(a, b) for a, b in zip(g, r, strict=True)]
    theta, rho, errors = zip(*solved, strict=True)
    cell = fit_cells([groups[j] for j in ids])
    return {
        "trained": [prev.TRIALS[j] for j in ids],
        "inner": inner,
        "cell": cell.tolist(),
        "projection": projection,
        "theta": np.stack(theta).tolist(),
        "rho": rho,
        "errors": errors,
    }


def evaluate(n, row, features, docs, raw, fit):
    _, _, parent, src, ref = docs
    key = str(n)
    cell = np.array(src["fits"][key]["cell"])
    w = np.array(ref["fits"][key]["weights"]["common"]["theta"])[0]
    initial = np.array(parent["fits"][key]["theta"])[extra.BASE]
    x, z, _, _, anchor, early = extra.stage(features, cell, w, initial)
    labels = first.prior.cells(x)
    b = raw - np.array(fit["cell"])[labels]
    signal = remove(z[..., extra.BASE, :], b, fit["projection"])
    coeff = np.einsum("hspmi,mij->hspmj", signal, np.array(fit["theta"]))
    add = np.einsum("hspmj,hsptj->hspmt", coeff, x)
    u = np.where(early[:, :, :, None], (anchor[:, :, :, None] + add).clip(0, 1), 0.0)
    u = np.concatenate([u, anchor[:, :, :, None]], axis=3)
    original, base, y, masks, steps, flips = row[0][1]
    late = original[:, :, :, extra.BASE : extra.BASE + 1]
    p = late + u * (base[:, None, :, None] - late)
    off = p[:, :, :, -1:]
    v = off + x[:, :, :, None, :, 15].clip(0, 1) * (p - off)
    fourth = x[..., 0, 1, None, None] == 1
    pred = np.stack([v, np.where(fourth, v, off), np.where(fourth, off, v)], -2)
    assert not np.where(
        early[:, :, :, None, None, :], 0, pred - late[..., None, :]
    ).any()
    assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
    checks = port.prior.audit(pred, steps, flips)
    target = y[:, None, None, None, None, :]
    gain = (base[:, None, :, None, None, :] - target) ** 2 - (pred - target) ** 2
    scores = np.einsum("hspmkt,p->hsmkt", gain, prev.old.W)
    return (np.einsum("hsmkt,lht->hslmk", scores, masks), masks.sum(-1)), checks


def report(lock):
    path = prev.ROOT / "rtm-autoresearch-3058-early-score.json"
    assert port.export.old.sha(path) == lock
    source = json.loads(path.read_text())
    path = prev.ROOT / "rtm-autoresearch-3050-opportunity.json"
    assert port.export.old.sha(path) == source["source"]
    docs = port.prior.sources(json.loads(path.read_text())["source"])
    path = prev.ROOT / "rtm-autoresearch-3030-nested.json"
    assert port.export.old.sha(path) == docs[1]["source"]
    models = {
        tuple(f["trained"]): f for f in json.loads(path.read_text())["innerModels"]
    }
    signal, _ = port.signals(source["ports"])
    data, features = first.prior.materials()
    scores = []
    fits = {}
    for i, n in enumerate(prev.TRIALS):
        doc = train(features, signal, i, models)
        assert n not in doc["trained"]
        original = docs[1]["fits"][str(n)]
        np.testing.assert_allclose(
            doc["theta"][0], original["theta"][0], rtol=1e-10, atol=1e-11
        )
        score, doc["checks"] = evaluate(n, data[i], features[i], docs, signal[i], doc)
        fits[n] = doc
        scores.append(score)
        print("held", n, file=sys.stderr, flush=True)
    rows = {}
    for key, old, count, by, m in first.study.partial.aggregate(scores, source):
        baseline = np.array(old["byTrial"])
        np.testing.assert_allclose(
            by[:, [0, -1]], baseline[:, [0, -1]], atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            by[:, :, 1] + by[:, :, 2], by[:, :, 0] + by[:, -1:, 0], atol=1e-13, rtol=0
        )
        controls = docs[0]["rows"][key]["means"]
        refs = {name: controls[name][1] for name in ("direct", "mixed", "mlp64")}
        rows[key] = {
            "counts": count.tolist(),
            "byTrial": by.tolist(),
            "controls": refs,
            "means": dict(zip(port.NAMES, m.tolist(), strict=True)),
        }
    return {
        "run": 3066,
        "source": lock,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "models": port.NAMES,
        "fits": fits,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
