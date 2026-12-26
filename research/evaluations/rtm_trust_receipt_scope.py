"""R1489. Estimate a provenance check's value across 64 possible queries before the first live observation."""

import numpy as np
import rtm_trust_receipt_horizon as h
import torch

fit, plan, b, digest = h.fit, h.plan, h.b, h.digest
four, p = fit.four, fit.four.p
PATH = plan.trial.root / "rtm-autoresearch-1489-scope.json.gz"
EPS = 1e-6


def projection(models):
    assert models.shape == (2, 99, 16, 16)
    bits = (np.arange(16)[None, :] >> np.arange(4)[:, None]) & 1
    masks = models @ bits.T
    y = np.stack(
        [
            masks[r, :, g, t]
            for r in range(2)
            for g in range(16)
            for t in range(4)
            if g >> t & 1
        ],
        1,
    )
    assert y.shape == (99, 64) and y.min() >= 0 and y.max() <= 1 + 1e-12
    return y.clip(0, 1)


def summarize(pi, u, v, project):
    assert min(pi.min(), u.min(), v.min()) > 0
    joint = np.stack((pi, u, v, u * v / pi))
    z = joint[3].sum()
    joint = joint / joint.sum()
    survey = joint @ project
    w = joint.sum(1)
    qc = np.array([w[1] + w[3], w[2] + w[3]])
    scores = []
    for bit, q in enumerate(qc, 1):
        on = survey[[bit, 3]].sum(0) / q
        off = survey[[0, 3 - bit]].sum(0) / (1 - q)
        value = q * (1 - q) * (on - off) ** 2
        center = survey.sum(0)
        np.testing.assert_allclose(q * on + (1 - q) * off, center, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            q * (on - center) ** 2 + (1 - q) * (off - center) ** 2,
            value,
            atol=1e-12,
            rtol=0,
        )
        scores.append(value)
    return z, qc, np.array(scores)


def features(q, values, current, c):
    assert q.shape == current.shape == c.shape == values.shape[:-1] and q.shape[-1] == 2
    v, m = values.mean(-1), values.max(-1)

    def scale(x):
        return np.log1p(x / EPS) / 13

    def ratio(x):
        return (x - x[..., ::-1]) / (x.sum(-1, keepdims=True) + EPS)

    x = np.stack(
        [
            np.ones_like(q),
            2 * q - 1,
            scale(v),
            scale(m),
            ratio(v),
            abs(ratio(m)),
            2 * current - 1,
            scale(c),
        ],
        -1,
    )
    assert abs(x).max() <= 1 and np.isfinite(x).all()
    return x, {
        "scope_mean": v,
        "scope_max": m,
        "scope_current": c,
        "scope_off": v + c / 64,
    }


def extract(source, training, weights, project, state):
    rows = []
    for i, item in enumerate(source["entries"]):
        version = item["version"]
        with (p.blind.tx.trial.fresh if training else p.fresh).active(version):
            pairs = (
                four.train_pairs(i, item["data"])
                if training
                else four.held_pairs(version, item["data"])
            )
            for _, pair, j in pairs:
                u, v = [weights.posterior([pair[k]])[0].numpy() for k in (j, 1 - j)]
                rows.append(summarize(weights.prior.numpy(), u, v, project))
    z, q, values = map(np.stack, zip(*rows, strict=True))
    assert values.shape == (256, 2, 64)
    np.testing.assert_allclose(z, state["z"], atol=1e-12, rtol=0)
    w = np.array(state["mass"])[:, 0]
    y = np.array(state["forecast"])[:, 0]
    c = plan.split(w, y)[2]
    current = w[:, 1:3] + w[:, 3:4]
    x, scores = features(q, values, current, c)
    return {
        "x": x.tolist(),
        "scores": {k: v.tolist() for k, v in scores.items()},
        "projection": digest(values.tolist()),
        "source": digest(source),
    }


def run():
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    project = projection(weights.models[0].numpy())
    raw = b.fresh.read(four.PATH)
    assert digest(raw) == fit.LOCK
    data = {
        "run": 1489,
        "weights": weights.digest,
        "parent": fit.LOCK,
        "probes": digest(project.tolist()),
    }
    for name, path in (("train", p.blind.tx.trial.PATH), ("held", p.OBS)):
        source = b.fresh.read(path)
        assert digest(source) == raw[name]["source"]
        data[name] = extract(source, name == "train", weights, project, raw[name])
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = run()
    b.fresh.write(PATH, doc)
    assert doc == b.fresh.read(PATH)
    print(digest(doc))
