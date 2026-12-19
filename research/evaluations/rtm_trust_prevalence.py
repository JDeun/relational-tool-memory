"""R1244. Reweight training scenarios without changing observed inputs."""

import numpy as np
import rtm_trust_four_score as baseline
import torch

trial = baseline.trial
b, root, fit = trial.b, trial.root, trial.fit
PATH = root / "rtm-autoresearch-1244-prevalence.json.gz"
BATCH = fit.BATCH
predict = fit.predict


def train_one(train, signal, device, prevalence):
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
        p = predict(signal(w, ids).reshape(8, 4), mass[blocks])
        weight = torch.where(blocks < 192, 2 * prevalence, 2 * (1 - prevalence))
        loss = 1000 * ((p - y[blocks]).square() * weight[:, None]).mean()
        loss.backward()
        assert w.grad.isfinite().all() and loss.isfinite()
        opt.step()
        losses.append(float(loss.detach()))
    assert w.isfinite().all()
    return w.detach(), losses


def prepare():
    parent = baseline.read(None, baseline.DIRECT)
    doc = trial.inputs()
    train = doc["train"]
    m, d, _ = fit.inputs(train["x"] + doc["held"]["x"], "cpu")

    def signal(w, ids):
        return trial.internal.direct.model.bilinear(m[ids], d[ids], w).sigmoid() - 0.5

    old, z, mass = trial.observed.original()
    outcomes, meta = {}, {}
    targets = torch.tensor(train["y"], dtype=torch.float64)
    obs = torch.tensor(train["mass"], dtype=torch.float64)
    neutral = predict(torch.zeros(384, 4, dtype=torch.float64), obs)
    for t in (0.5, 0.75, 1.0, 0.25, 0.0):
        name = f"share_{int(t * 100)}"
        w, loss = train_one(train, signal, "cpu", t)
        delta = signal(w, torch.arange(3072))
        weights, info = trial.select(
            train, delta, {"matrix": w.tolist(), "trainingLoss": loss}
        )
        p = predict(delta[:1536].double().reshape(384, 4), obs)
        gain = ((neutral - targets).square() - (p - targets).square()).reshape(
            2, 64, 3, 16
        ).mean((1, 2, 3)) * 0.75
        assert abs(info["trainingGain"] - float(gain.mean())) < 1e-12
        v = z.copy()
        v[:, 16:] = trial.observed.correct(mass, weights / 1.6).reshape(128, 48, 4, 2)
        for i, cut in enumerate(old["firstDifference"]["active"]):
            np.testing.assert_allclose(
                v[2 * i, :cut], v[2 * i + 1, :cut], rtol=0, atol=1e-10
            )
        pred = {"joint": v.tolist(), "log": weights.tolist()}
        if t == 0.5:
            assert (
                info == parent["meta"]["four_bilinear"]
                and pred == parent["forecasts"]["four_bilinear"]
            )
        else:
            outcomes[name] = pred
        meta[name] = info | {"trainingByScenario": gain.tolist()}
    return {"run": 1244, "parent": baseline.DIRECT, "forecasts": outcomes, "meta": meta}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(trial.digest(doc))
