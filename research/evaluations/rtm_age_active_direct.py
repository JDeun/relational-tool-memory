"""R1055. Freeze active-state predictions without evaluation labels."""

import numpy as np
import rtm_age_active_inputs as data
import rtm_age_active_train as train
import torch

fit = train.fit
old, b, root, digest = data.old, data.b, data.root, data.digest
model = old.model
PATH = root / "rtm-autoresearch-1055-forecasts.json.gz"


def inputs():
    doc = b.fresh.read(data.PATH)
    assert digest(doc) == train.DIGEST and set(doc["held"]) == {"x"}
    assert doc["source"] == old.SOURCE
    return doc


def split(flat):
    assert flat.shape == (12288,) and flat.min() >= 0 and flat.max() <= 1
    return {
        "pairs": flat[:8192].reshape(2, 4, 8, 2, 64),
        "mixed": flat[8192:].reshape(4, 2, 8, 64),
    }


def predict(rows, signal):
    z = fit.masses(torch.tensor(rows, dtype=torch.float64))
    s = torch.tensor(signal, dtype=torch.float64).reshape(-1)
    assert len(s) == len(z) == 12288 and s.isfinite().all() and s.abs().max() <= 1
    return {
        name: {k: v.tolist() for k, v in split(fit.combine(value, s).numpy()).items()}
        for name, value in (("active", fit.classify(z)), ("tool", z))
    }


def calibrate(doc):
    def values(inp):
        z = fit.masses(torch.tensor(inp, dtype=torch.float64))
        a, c = z[:, 2], z[:, 3]
        ok = (a > 0) & (c > 0)
        odds = torch.zeros_like(c)
        odds[ok] = c[ok].log() - a[ok].log()
        return z, torch.stack((ok.double(), odds), 1)

    z, x = values(doc["train"]["x"])
    target = torch.tensor(doc["train"]["y"], dtype=torch.float64).reshape(-1)
    params = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([params], lr=0.01)
    mass = fit.classify(z)
    losses = []
    for ids in torch.tensor(doc["order"]):
        opt.zero_grad(set_to_none=True)
        s = (x[ids] @ params) / 16
        loss = (fit.combine(mass[ids], s) - target[ids]).square().mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    _, test = values(doc["held"]["x"])
    s = (test @ params.detach()) / 16
    assert s.abs().max() <= 1 and not s[::64].any()
    return {
        "coef": params.tolist(),
        "loss": losses,
        "signal": s.tolist(),
        **predict(doc["held"]["x"], s.numpy()),
    }


def prepare():
    doc = inputs()
    rows = doc["held"]["x"]
    earlier = b.fresh.read(old.data.PATH)
    assert digest(earlier) == old.SOURCE
    base = predict(rows, np.zeros(12288))
    frozen = old.data.score.frozen()
    for k, z in frozen.items():
        current = z[..., 3, :, :, :]
        np.testing.assert_allclose(
            base["tool"][k], current[..., 1].sum(-1), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            base["active"][k], current[..., 1:3, :].sum((-1, -2)), atol=1e-12, rtol=0
        )
    outputs = {"live_calibration": calibrate(doc)}
    for name in ("linear", "bilinear", "reverse", "task"):
        fn = model.linear if name == "linear" else model.bilinear

        def direct(m, d, w, read=fn):
            return read(m, d, w).sigmoid() - 0.5

        reverse = name == "reverse"
        source = doc
        if name == "task":
            source = doc | {"train": doc["train"] | {"y": earlier["train"]["y"]}}
        w, loss = fit.fit(source, direct, "cpu", reverse, task=name == "task")
        m, d, z = fit.inputs(rows, "cpu", reverse)
        s = direct(m, d, w)
        assert w.norm() > 0 and w.isfinite().all() and not s[::64].any()
        assert not direct(m, d, torch.zeros_like(w)).any()
        assert not direct(m, torch.zeros_like(d), w).any()
        preds = predict(rows, s.numpy())
        for outcome, mass in (("tool", z), ("active", fit.classify(z))):
            y = np.concatenate(
                [np.asarray(preds[outcome][k]).ravel() for k in ("pairs", "mixed")]
            )
            np.testing.assert_allclose(
                fit.combine(mass, s).numpy(), y, atol=2e-6, rtol=0
            )
        outputs["live_" + name] = {
            "matrix": w.tolist(),
            "loss": loss,
            "signal": s.tolist(),
            **preds,
        }
    return {"run": 1055, "source": train.DIGEST, "base": base, "outputs": outputs}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc), flush=True)
