"""R3031–3037. Remove linearly predictable MLP6 components before fitting the extra read."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_nested as nested
import torch

first, extra, prev = nested.first, nested.extra, nested.prev


def apply(z, projection):
    p = np.array(projection["matrix"])
    resid = z - np.einsum("...i,imj->...mj", z[..., extra.BASE, :], p)
    resid[..., np.array(projection["zero"]), :] = 0.0
    return resid


def project(groups):
    chunks = []
    for z, d in groups:
        w = np.sqrt(np.sum(d**2, axis=-1) * prev.old.W)
        chunks.append((w[..., None, None] * z).reshape(-1, 6, 4))
    b = np.concatenate(chunks, axis=0)
    a = b[:, extra.BASE, :]
    gram = a.T @ a
    p = np.linalg.pinv(gram, rcond=1e-12, hermitian=True) @ (
        a.T @ b.reshape(len(a), -1)
    )
    residual = b - (a @ p).reshape(b.shape)
    orig = (b * b).sum((0, 2))
    left = (residual**2).sum((0, 2))
    ratio = np.divide(left, orig, out=np.zeros_like(orig), where=orig > 0)
    assert ratio.max() <= 1 + 1e-10
    cross = (a.T @ residual.reshape(len(a), -1)).reshape(4, 6, 4)
    scale = np.sqrt(orig * orig[extra.BASE])
    normalized = np.divide(
        np.linalg.norm(cross, axis=(0, 2)),
        scale,
        out=np.zeros_like(scale),
        where=scale > 0,
    )
    assert normalized.max() < 2e-6
    zero = ratio <= 1e-12
    assert zero[extra.BASE] and zero[-1]
    return {
        "matrix": p.reshape(4, 6, 4).tolist(),
        "gram": gram.tolist(),
        "energy": orig.tolist(),
        "ratio": ratio.tolist(),
        "zero": zero.tolist(),
        "orthogonality": normalized.tolist(),
    }


def training(features, held, models):
    parts = []
    inner = {}
    for i in range(5):
        if i == held:
            continue
        ids = nested.inner_ids(held, i)
        key = tuple(prev.TRIALS[j] for j in ids)
        model = models[key]
        assert (
            list(key) == model["trained"]
            and prev.TRIALS[i] not in key
            and prev.TRIALS[held] not in key
        )
        inner[prev.TRIALS[i]] = key
        parts.append(extra.stage(features[i], *nested.args(model)))
    projection = project([(z, d) for _, z, d, *_ in parts])
    blocks = [
        first.signed.moments(x, apply(z, projection), d, r, prev.old.W)
        for x, z, d, r, *_ in parts
    ]
    g, r = nested.pooled(blocks)
    solved = [first.signed.solve(a, b) for a, b in zip(g, r, strict=True)]
    theta, rho, errors = zip(*solved, strict=True)
    theta = np.stack(theta)
    assert not theta[-1].any() and not theta[extra.BASE].any()
    theta[-1] = theta[0]
    return {
        "inner": inner,
        "projection": projection,
        "theta": theta.tolist(),
        "rho": rho,
        "errors": errors,
    }


def evaluate(row, features, cell, w, initial, doc):
    x, z, _, _, anchor, early = extra.stage(features, cell, w, initial)
    u = first.apply(
        x, apply(z, doc["projection"]), anchor, early, np.array(doc["theta"])
    )
    original, b, y, masks, steps, flips = row[0][1]
    p = original[:, :, :, extra.BASE : extra.BASE + 1]
    base = b[:, None, :, None]
    after = p + u * (base - p)
    np.testing.assert_array_equal(after[:, :, :, extra.BASE], after[:, :, :, -1])
    np.testing.assert_array_equal(
        after[:, :, :, -1:], p + anchor[:, :, :, None] * (base - p)
    )
    np.testing.assert_array_equal(
        np.where(early[:, :, :, None], p, after), np.broadcast_to(p, after.shape)
    )
    checks = []
    for t in range(2):
        v = np.concatenate([after[:, t], u[:, t]], axis=2).transpose(0, 1, 3, 2)
        count, err = prev.prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    target = y[:, None, None, None, :]
    gain = (base - target) ** 2 - (after - target) ** 2
    values = np.stack([gain, u, after != after[:, :, :, -1:]], -2)
    scores = np.einsum("hspmkt,p->hsmkt", values, prev.old.W)
    return (np.einsum("hsmkt,lht->hslmk", scores, masks), masks.sum(-1)), checks


def report(lock):
    docs = []
    digest = lock
    for run in ("3030-nested", "3022-extra", "3015-centered"):
        path = prev.ROOT / f"rtm-autoresearch-{run}.json"
        assert prev.fit.model.sha(path) == digest
        doc = json.loads(path.read_text())
        docs.append(doc)
        digest = doc["source"]
    source, _, parent = docs
    src, ref = first.sources(digest)
    models = {tuple(f["trained"]): f for f in source["innerModels"]}
    assert len(models) == 10
    data, features = first.prior.materials()
    fits = {}
    scores = []
    for i, n in enumerate(prev.TRIALS):
        cell = np.array(src["fits"][str(n)]["cell"])
        w = np.array(ref["fits"][str(n)]["weights"]["common"]["theta"])[0]
        initial = np.array(parent["fits"][str(n)]["theta"])[extra.BASE]
        doc = training(features, i, models)
        assert {str(k): list(v) for k, v in doc["inner"].items()} == source["fits"][
            str(n)
        ]["inner"]
        s, doc["checks"] = evaluate(data[i], features[i], cell, w, initial, doc)
        scores.append(s)
        fits[n] = doc
        print("held", n, file=sys.stderr, flush=True)
    rows = {}
    for key, old, count, by, m in first.study.partial.aggregate(scores, source):
        baseline = np.array(old["byTrial"])
        np.testing.assert_allclose(by[:, -1], baseline[:, -1], atol=1e-13, rtol=0)
        np.testing.assert_array_equal(by[:, extra.BASE], by[:, -1])
        rows[key] = {
            "counts": count.tolist(),
            "byTrial": by.tolist(),
            "means": dict(zip(extra.NAMES, m.tolist(), strict=True)),
        }
    return {
        "run": 3037,
        "source": lock,
        "columns": extra.COLUMNS,
        "trials": prev.TRIALS,
        "models": extra.NAMES,
        "fits": fits,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
