"""R3038–3043. Gate the additional signal by the online return probability."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_projection as proj
import torch

prev, extra, first = proj.prev, proj.extra, proj.first
COLUMNS = ("full", "return", "constant", "base", "mass", "weightedReturn")


def moments(features):
    x, _, early, *_ = features
    g = x[..., 15]
    assert g.min() >= -1e-12 and g.max() <= 1 + 1e-12
    w = early * prev.old.W[None, None, :, None]
    return np.array([np.sum(g.clip(0, 1) * w), w.sum()])


def constant(stats, held):
    total = sum(v for i, v in enumerate(stats) if i != held)
    assert 0 <= total[0] <= total[1] and total[1] > 0
    return float(total[0] / total[1])


def combine(base, p, g, c):
    assert 0 <= c <= 1
    diff = p - base
    return np.stack(
        [
            p,
            base + g.clip(0, 1) * diff,
            base + c * diff,
            np.broadcast_to(base, p.shape),
        ],
        -2,
    )


def evaluate(row, features, cell, w, initial, doc, c):
    x, z, _, _, anchor, early = extra.stage(features, cell, w, initial)
    u = first.apply(
        x, proj.apply(z, doc["projection"]), anchor, early, np.array(doc["theta"])
    )
    original, b, y, masks, steps, flips = row[0][1]
    late = original[:, :, :, extra.BASE : extra.BASE + 1]
    base = b[:, None, :, None]
    p = late + u * (base - late)
    g = x[:, :, :, None, :, 15]
    pred = combine(p[:, :, :, -1:], p, g, c)
    assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
    np.testing.assert_array_equal(pred[:, :, :, extra.BASE], pred[:, :, :, -1])
    np.testing.assert_array_equal(
        pred[:, :, :, -1], np.broadcast_to(p[:, :, :, -1:], pred[:, :, :, -1].shape)
    )
    assert not np.where(
        early[:, :, :, None, None, :], 0, pred - late[..., None, :]
    ).any()
    checks = []
    for t in range(2):
        v = pred[:, t].transpose(0, 1, 4, 2, 3).reshape(256, 9, 64, -1)
        count, err = prev.prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    target = y[:, None, None, None, None, :]
    gain = (base[..., None, :] - target) ** 2 - (pred - target) ** 2
    mass = np.broadcast_to(early[:, :, :, None], p.shape)
    values = np.concatenate([gain, np.stack([mass, mass * g.clip(0, 1)], -2)], -2)
    scores = np.einsum("hspmkt,p->hsmkt", values, prev.old.W)
    return (np.einsum("hsmkt,lht->hslmk", scores, masks), masks.sum(-1)), checks


def report(lock):
    docs = []
    digest = lock
    for run in ("3037-projection", "3030-nested", "3022-extra", "3015-centered"):
        path = prev.ROOT / f"rtm-autoresearch-{run}.json"
        assert prev.fit.model.sha(path) == digest
        doc = json.loads(path.read_text())
        docs.append(doc)
        digest = doc["source"]
    source, _, _, parent = docs
    src, ref = first.sources(digest)
    data, features = first.prior.materials()
    stats = [moments(v) for v in features]
    fits = {}
    scores = []
    for i, n in enumerate(prev.TRIALS):
        cell = np.array(src["fits"][str(n)]["cell"])
        w = np.array(ref["fits"][str(n)]["weights"]["common"]["theta"])[0]
        initial = np.array(parent["fits"][str(n)]["theta"])[extra.BASE]
        c = constant(stats, i)
        s, checks = evaluate(
            data[i], features[i], cell, w, initial, source["fits"][str(n)], c
        )
        scores.append(s)
        fits[n] = {
            "constant": c,
            "checks": checks,
            "trained": [j for j in prev.TRIALS if j != n],
        }
    rows = {}
    for key, old, count, by, m in first.study.partial.aggregate(scores, source):
        baseline = np.array(old["byTrial"])
        np.testing.assert_allclose(by[:, :, 0], baseline[:, :, 0], atol=1e-13, rtol=0)
        np.testing.assert_allclose(by[:, -1, 3], baseline[:, -1, 0], atol=1e-13, rtol=0)
        np.testing.assert_array_equal(by[:, extra.BASE], by[:, -1])
        rows[key] = {
            "counts": count.tolist(),
            "byTrial": by.tolist(),
            "means": dict(zip(extra.NAMES, m.tolist(), strict=True)),
        }
    return {
        "run": 3043,
        "source": lock,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "models": extra.NAMES,
        "fits": fits,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
