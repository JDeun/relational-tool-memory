"""R1246. Agreement of four writes, each trained without one tool family."""

import numpy as np
import rtm_trust_four_paths as trial
import torch

b, root, fit = trial.b, trial.root, trial.fit
PATH = root / "rtm-autoresearch-1246-agreement.json.gz"


def family(ids):
    return (ids // 24) % 4


def combine(w):
    assert w.shape[0] == w.shape[-1] == 4 and np.isfinite(w).all()
    rel = w - w.mean(-1, keepdims=True)
    shared = np.where(
        rel.min(0) > 0, rel.min(0), np.where(rel.max(0) < 0, rel.max(0), 0.0)
    )
    ranks = np.sign(w[..., None] - w[..., None, :])
    same = (ranks == ranks[:1]).all((0, -1, -2))
    mean = w.mean(0)
    return {"agree": shared, "mean": mean, "rank": mean * same[..., None]} | {
        f"omit_{i}": v for i, v in enumerate(w)
    }


def train_one(train, signal, device, omitted):
    mass = torch.tensor(train["mass"], device=device, dtype=torch.float32)
    y = torch.tensor(train["y"], device=device, dtype=torch.float32)
    assert mass.shape == (384, 16, 4, 2) and y.shape == (384, 16) and mass.min() >= 0
    order = torch.tensor(train["order"], device=device, dtype=torch.long)
    assert order.shape == (192, 8)
    for epoch in order.reshape(4, -1):
        assert torch.equal(epoch.sort().values, torch.arange(384, device=device))
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for blocks in order:
        ids = (blocks[:, None] * 4 + torch.arange(4, device=device)).flatten()
        opt.zero_grad(set_to_none=True)
        p = fit.predict(signal(w, ids).reshape(8, 4), mass[blocks])
        weight = (family(blocks) != omitted).float() * (4 / 3)
        loss = 1000 * ((p - y[blocks]).square() * weight[:, None]).mean()
        loss.backward()
        assert w.grad.isfinite().all() and loss.isfinite()
        opt.step()
        losses.append(float(loss.detach()))
    assert w.isfinite().all()
    return w.detach(), losses


def prepare():
    doc = trial.inputs()
    train = doc["train"]
    m, d, _ = fit.inputs(train["x"] + doc["held"]["x"], "cpu")

    def signal(w, ids):
        return trial.internal.direct.model.bilinear(m[ids], d[ids], w).sigmoid() - 0.5

    old, z, mass = trial.observed.original()
    outcomes, meta = {}, {}
    targets = torch.tensor(train["y"], dtype=torch.float64)
    obs = torch.tensor(train["mass"], dtype=torch.float64)
    neutral = fit.predict(torch.zeros(384, 4, dtype=torch.float64), obs)
    components = []
    ids = torch.arange(384)
    for i in range(4):
        w, loss = train_one(train, signal, "cpu", i)
        delta = signal(w, torch.arange(3072))
        test, info = trial.select(train, delta, {"matrix": w.tolist(), "loss": loss})
        train_d = delta[:1536].double().reshape(384, 4)
        p = fit.predict(train_d, obs)
        gain = ((neutral - targets).square() - (p - targets).square()).mean(1) * 0.75
        folds = [float(gain[family(ids) == k].mean()) for k in range(4)]
        assert abs(np.mean(folds) - info["trainingGain"]) < 1e-12
        meta[str(i)] = info | {
            "families": folds,
            "excluded": folds[i],
            "included": float(gain[family(ids) != i].mean()),
        }
        components.append(test)
    for k, weights in combine(np.stack(components)).items():
        v = z.copy()
        v[:, 16:] = trial.observed.correct(mass, weights / 1.6).reshape(128, 48, 4, 2)
        for i, cut in enumerate(old["firstDifference"]["active"]):
            np.testing.assert_allclose(
                v[2 * i, :cut], v[2 * i + 1, :cut], rtol=0, atol=1e-10
            )
            mask = np.array(trial.observed.study.CUTS) <= cut
            np.testing.assert_allclose(
                weights[2 * i, mask], weights[2 * i + 1, mask], rtol=0, atol=1e-10
            )
        outcomes[k] = {
            "joint": v.tolist(),
            "log": weights.tolist(),
            "changed": int(np.count_nonzero(np.ptp(weights, axis=-1))),
        }
    return {
        "run": 1246,
        "inputs": fit.DIGEST,
        "forecasts": outcomes,
        "meta": meta,
        "budget": {
            "updates": 768,
            "matrices": 4,
            "scalars": 256,
            "viewsPerHistory": 48,
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(trial.digest(doc))
