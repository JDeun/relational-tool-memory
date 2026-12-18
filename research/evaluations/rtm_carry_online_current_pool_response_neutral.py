"""R2993–3000. Read the verified record before subsequent evidence arrives."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_partial as partial
import torch

prev = partial.prev
NAMES = (*prev.MODELS, "common")
TRAIN = (*prev.MODELS[:-1], "common")
COLUMNS = ("keep", "learned", "earlyGain", "lateGain", "mass", "withhold")


def certificate(ref):
    out = {}
    for key, row in ref["rows"].items():
        p, q, m, h, t, d, e = row["means"]["internal"]
        pair = np.array([m - p, q - m])
        square = np.array([e, d - e])
        assert min(square) >= -1e-15
        slope = pair + square
        np.testing.assert_allclose(
            [
                p + (slope * 0.5 - square * 0.25).sum(),
                p + slope[0] * 0.5 - square[0] * 0.25,
            ],
            [h, t],
            atol=1e-13,
            rtol=0,
        )
        out[key] = {"slopes": slope.tolist(), "curvature": square.tolist()}
    keys = ("usual/fourth/all", "shifted/alarm/all")
    joint = np.sum([out[k]["slopes"] for k in keys], 0)
    return {
        "rows": out,
        "keys": keys,
        "sum": joint.tolist(),
        "excluded": bool(
            (joint < 0).all()
            and ref["rows"]["shifted/fourth/fault"]["means"]["internal"][0] < 0
        ),
    }


def neutral(n, i, archive):
    # Rebuild the no-evidence input from verification-only information.
    d, stops, raw, _, _ = prev.read.panels.archive.inputs(n)
    neutral = raw.copy()
    neutral[..., 1, 4] = 0.0
    idx = archive["index"][i, ..., 1]
    np.testing.assert_array_equal(archive["inputs"][idx], neutral)
    h, p = np.indices((256, 9))
    pos = np.stack([idx[h, p, stop] for stop in stops], 1)
    z = np.tanh(archive["scores"][:6, pos]).transpose(1, 2, 3, 0, 4)
    assert z.shape == (256, 2, 9, 6, 4) and not z[..., 5, :].any()
    active = np.stack(
        [np.arange(64) >= d["steps"][h, stop, None] + 2 for stop in stops], 1
    )
    observed = (d["steps"][:, :, None] == np.arange(64)).any(1)
    live = np.cumsum(active & observed[:, None, None, :], -1) > 0
    early = active & ~live
    return z, early


def prepare(n, i, row, archive):
    ((x, _, _, _), (original, b, y, *_)), _, _ = row
    z, early = neutral(n, i, archive)
    delta = np.where(early, b[:, None] - original[:, :, :, 0], 0.0)
    assert not ((original - original[:, :, :, :1]) * early[:, :, :, None]).any()
    return x, z, early, delta, original[:, :, :, 0] - y[:, None, None]


def moments(x, z, early, delta, residual):
    h, s, p, t = np.nonzero(early & (delta != 0))
    scale = np.sqrt(prev.old.W[p])
    dx = x[h, s, p, t] * (delta[h, s, p, t] * scale)[:, None]
    target = -residual[h, s, p, t] * scale
    out = {}
    for i, name in enumerate(TRAIN):
        if name == "common":
            phi = dx
        else:
            phi = np.concatenate(
                [dx, (z[h, s, p, i, :, None] * dx[:, None, :]).reshape(len(h), 80)], 1
            )
        out[name] = phi.T @ phi, phi.T @ target
    return out


def solve(g, r):
    assert g.shape == (len(r), len(r))
    rho = np.trace(g) / len(r)
    if rho == 0:
        assert not r.any() and not g.any()
        return np.zeros_like(r), 0.0, 0.0
    mat = g / rho + np.eye(len(r))
    rhs = r / rho
    v = np.linalg.solve(mat, rhs)
    err = float(np.linalg.norm(mat @ v - rhs) / max(1e-30, np.linalg.norm(rhs)))
    assert err < 1e-10 and np.isfinite(v).all()
    return v, float(rho), err


def fit(stats, held):
    train = [i for i in range(5) if i != held]
    assert len(train) == 4
    weights = {}
    for name in TRAIN:
        g, r = (
            np.sum(q, axis=0)
            for q in zip(*(stats[j][name] for j in train), strict=True)
        )
        v, rho, err = solve(g, r)
        weights[name] = {"theta": v.reshape(-1, 20).tolist(), "rho": rho, "error": err}
    return {"trained": [prev.TRIALS[i] for i in train], "weights": weights}


def decisions(features, weights):
    x, z, early, _, _ = features
    out = []
    for i, name in enumerate(NAMES):
        w = np.array(weights["internal" if name == "relationOff" else name]["theta"])
        coeff = w[0] if name == "common" else w[0] + z[:, :, :, i] @ w[1:]
        u = np.einsum("...tj,...j->...t", x, coeff)
        out.append(np.where(early, u.clip(0, 1), 0.0))
    return np.stack(out, 3)


def evaluate(row, features, weights):
    original, b, y, masks, steps, flips = row[0][1]
    before = np.concatenate([original, original[:, :, :, :1]], 3)
    u = decisions(features, weights)
    early = features[2][:, :, :, None]
    base = b[:, None, :, None]
    after = before + u * (base - before)
    np.testing.assert_array_equal(np.where(early, before, after), before)
    assert after.min() >= -1e-12 and after.max() <= 1 + 1e-12
    checks = []
    for t in range(2):
        v = np.concatenate([after[:, t], u[:, t]], axis=2).transpose(0, 1, 3, 2)
        count, err = prev.prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    target = y[:, None, None, None, :]
    raw = (base - target) ** 2
    gain = raw - (after - target) ** 2
    values = np.stack(
        (
            raw - (before - target) ** 2,
            gain,
            gain * early,
            gain * ~early,
            np.broadcast_to(early, gain.shape),
            u,
        ),
        -2,
    )
    scores = np.einsum("hspmkt,p->hsmkt", values, prev.old.W)
    return (np.einsum("hsmkt,lht->hslmk", scores, masks), masks.sum(-1)), checks


def report(lock):
    path = prev.ROOT / "rtm-autoresearch-2992-partial.json"
    assert prev.fit.model.sha(path) == lock
    src = json.loads(path.read_text())
    proof = certificate(src)
    assert prev.fit.model.sha(prev.read.PATH) == prev.prev.skip.LOCK
    data = prev.load()
    with np.load(prev.read.PATH) as f:
        assert tuple(f["names"][:6]) == prev.MODELS
        archive = {k: f[k] for k in ("inputs", "index", "scores")}
    features = [prepare(n, i, data[i], archive) for i, n in enumerate(prev.TRIALS)]
    stats = [moments(*f) for f in features]
    fits = {}
    scores = []
    for i, n in enumerate(prev.TRIALS):
        doc = fit(stats, i)
        assert n not in doc["trained"]
        s, doc["checks"] = evaluate(data[i], features[i], doc["weights"])
        fits[n] = doc
        scores.append(s)
    rows = {}
    for key, ref, count, by, m in partial.aggregate(scores, src):
        np.testing.assert_allclose(
            by[:, :6, 0], np.array(ref["byTrial"])[:, :, 0], rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(
            by[:, :6, 3], np.array(ref["byTrial"])[:, :, 1], rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(
            by[:, :, 1], by[:, :, 2] + by[:, :, 3], rtol=0, atol=1e-13
        )
        rows[key] = {
            "counts": count.tolist(),
            "byTrial": by.tolist(),
            "means": dict(zip(NAMES, m.tolist(), strict=True)),
        }
    return {
        "run": 3000,
        "source": lock,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "models": NAMES,
        "certificate": proof,
        "fits": fits,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
