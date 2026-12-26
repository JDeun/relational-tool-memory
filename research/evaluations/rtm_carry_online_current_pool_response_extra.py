"""R3016–3022. Does RTM add anything beyond the stronger MLP6 reader?"""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_centered as first
import torch

prev = first.prev
BASE = prev.MODELS.index("mlp6")
NAMES = (*prev.MODELS[:-1], "noExtra")
COLUMNS = ("gain", "withhold", "changed")


def stage(features, cell, w, initial):
    x, z, d, _, anchor, early = first.centered(features, cell, w)
    coeff = z[:, :, :, BASE] @ initial
    add = np.einsum("hspmj,hspj->hspm", x, coeff)
    u = np.where(early, (anchor + add).clip(0.0, 1.0), 0.0)
    return x, z, d, features[-1] + d * u, u, early


def train(features, held, cell, w, initial):
    train = [j for j in range(5) if j != held]
    assert len(train) == 4
    stats = []
    for j in train:
        x, z, d, r, _, _ = stage(features[j], cell, w, initial)
        stats.append(first.signed.moments(x, z, d, r, prev.old.W))
    g, r = [np.sum(v, axis=0) for v in zip(*stats, strict=True)]
    solved = [first.signed.solve(a, b) for a, b in zip(g, r, strict=True)]
    theta, rho, errors = zip(*solved, strict=True)
    theta = np.stack(theta)
    assert not theta[-1].any()
    theta[-1] = theta[0]
    return {
        "trained": [prev.TRIALS[j] for j in train],
        "rho": rho,
        "errors": errors,
        "theta": theta.tolist(),
    }


def predict(row, features, cell, w, initial, extra):
    x, z, _, _, anchor, early = stage(features, cell, w, initial)
    u = first.apply(x, z, anchor, early, extra)
    original, b, *_ = row[0][1]
    base = b[:, None, :, None]
    p = original[:, :, :, BASE : BASE + 1]
    after = p + u * (base - p)
    np.testing.assert_array_equal(
        np.where(early[:, :, :, None], p, after), np.broadcast_to(p, after.shape)
    )
    np.testing.assert_array_equal(
        after[:, :, :, -1:], p + anchor[:, :, :, None] * (base - p)
    )
    return after, u


def evaluate(row, features, cell, w, initial, extra):
    _, b, y, masks, steps, flips = row[0][1]
    after, u = predict(row, features, cell, w, initial, extra)
    checks = []
    for t in range(2):
        v = np.concatenate([after[:, t], u[:, t]], axis=2).transpose(0, 1, 3, 2)
        count, err = prev.prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    target = y[:, None, None, None, :]
    gain = (b[:, None, :, None] - target) ** 2 - (after - target) ** 2
    values = np.stack([gain, u, after != after[:, :, :, -1:]], -2)
    scores = np.einsum("hspmkt,p->hsmkt", values, prev.old.W)
    return (np.einsum("hsmkt,lht->hslmk", scores, masks), masks.sum(-1)), checks


def report(lock):
    path = prev.ROOT / "rtm-autoresearch-3015-centered.json"
    assert prev.fit.model.sha(path) == lock
    parent = json.loads(path.read_text())
    src, ref = first.sources(parent["source"])
    data, features = first.prior.materials()
    fits = {}
    scores = []
    for i, n in enumerate(prev.TRIALS):
        cell = np.array(src["fits"][str(n)]["cell"])
        base = ref["fits"][str(n)]
        w = np.array(base["weights"]["common"]["theta"])[0]
        initial = np.array(parent["fits"][str(n)]["theta"])[BASE]
        doc = train(features, i, cell, w, initial)
        assert (
            doc["trained"]
            == base["trained"]
            == parent["fits"][str(n)]["trained"]
            == src["fits"][str(n)]["trained"]
        )
        assert n not in doc["trained"]
        s, doc["checks"] = evaluate(
            data[i], features[i], cell, w, initial, np.array(doc["theta"])
        )
        fits[n] = doc
        scores.append(s)
        print("held", n, file=sys.stderr, flush=True)
    rows = {}
    for key, old, count, by, m in first.study.partial.aggregate(scores, parent):
        baseline = np.array(old["byTrial"])[:, BASE]
        np.testing.assert_allclose(
            by[:, -1, :2], baseline[:, [1, 4]], atol=1e-13, rtol=0
        )
        assert not by[:, -1, 2].any()
        rows[key] = {
            "counts": count.tolist(),
            "byTrial": by.tolist(),
            "means": dict(zip(NAMES, m.tolist(), strict=True)),
        }
    return {
        "run": 3022,
        "source": lock,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "models": NAMES,
        "fits": fits,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
