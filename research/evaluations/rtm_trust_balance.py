"""R1200–1201. Isolate the choice between a changed rule and an unreliable inspector."""

import numpy as np
import rtm_age_internal as old
import torch

direct, b, root = old.direct, old.b, old.root
fit, digest = direct.fit, direct.digest
PATH = root / "rtm-autoresearch-1200-forecasts.json.gz"


def source():
    doc = b.fresh.read(direct.data.PATH)
    assert digest(doc) == direct.SOURCE and set(doc["held"]) == {"x"}
    return doc


def encode(rows):
    z = 2 * np.asarray(rows).reshape(-1, 2, 4, 2)[:, 1]
    assert np.isfinite(z).all() and z.min() >= 0
    np.testing.assert_allclose(z.sum((1, 2)), 1, rtol=0, atol=1e-12)
    live = z[:, 1:3]
    c, f = live.sum(2).T
    a = c + f
    r = np.divide(c, a, out=np.full_like(a, 0.5), where=a > 0)
    support = (c > 0) & (f > 0)
    move = support & (np.abs(r - 0.5) > 1e-12)
    cond = np.divide(
        live[:, :, 1],
        live.sum(2),
        out=np.zeros_like(live[:, :, 1]),
        where=live.sum(2) > 0,
    )
    d = np.where(support, a * (cond[:, 0] - cond[:, 1]), 0.0)
    p = z[:, :, 1].sum(1)
    neutral = z.copy()
    for i, mass in ((1, c), (2, f)):
        neutral[move, i] = (z[move, i] / mass[move, None]) * (a[move, None] / 2)
    x = np.stack([neutral, z], axis=1).reshape(-1, 16) / 2
    np.testing.assert_allclose(neutral[:, 1:3].sum((1, 2)), a, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        neutral[:, :, 1].sum(1),
        p + np.where(move, d * (0.5 - r), 0),
        rtol=0,
        atol=1e-12,
    )
    return x, np.stack([p, d, r, move], 1)


def combine(z, s):
    p, d, r, move = z.unbind(1)
    t = (16 * s * move).expm1()
    step = r * (1 - r) * t / ((1 - r) + r * (16 * s * move).exp())
    return p + d * step, r + step


def forecast(z, s):
    assert np.isfinite(s).all() and np.abs(s).max() <= 1
    out = combine(torch.tensor(z), torch.tensor(s, dtype=torch.float64))
    p, d, r, mask = z.T
    scale = np.exp(16 * np.asarray(s) * mask)
    w = r * scale / ((1 - r) + r * scale)
    answers = {}
    for name, v, ref in zip(("tool", "weight"), out, (p + d * (w - r), w), strict=True):
        q = v.numpy()
        np.testing.assert_allclose(q, ref, rtol=0, atol=1e-12)
        assert q.min() >= -1e-12 and q.max() <= 1 + 1e-12
        answers[name] = q.clip(0, 1).tolist()
    return answers


def train(doc, x, z, kind):
    rev = kind == "reverse"
    fn = direct.model.linear if kind == "linear" else direct.model.bilinear
    m, delta, _ = fit.inputs(x, "cpu", rev)
    mass = torch.tensor(z, dtype=torch.float32)
    y = torch.tensor(doc["train"]["y"], dtype=torch.float32).reshape(-1)
    order = torch.tensor(doc["order"])
    assert order.shape == (512, 32) and len(y) == len(m) == 8192
    for ids in order.reshape(2, -1):
        assert torch.equal(ids.sort().values, torch.arange(len(y)))
    w = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    history = []
    for ids in order:
        opt.zero_grad(set_to_none=True)
        s = fn(m[ids], delta[ids], w).sigmoid() - 0.5
        pred, _ = combine(mass[ids], s)
        loss = (pred - y[ids]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        history.append(float(loss.detach()))
    assert w.norm() > 0 and w.isfinite().all()
    return w.detach(), history, fn


def prepare():
    doc = source()
    x, z = encode(doc["train"]["x"])
    held, mass = encode(doc["held"]["x"])
    for rows in (x, held):
        np.testing.assert_array_equal(rows[::64, :8], rows[::64, 8:])
    empty = forecast(mass, np.zeros(len(held)))
    outputs = {}
    for k in ("linear", "bilinear", "reverse"):
        w, loss, fn = train(doc, x, z, k)
        m, d, _ = fit.inputs(held, "cpu", k == "reverse")
        s = fn(m, d, w).sigmoid() - 0.5
        assert not s[mass[:, 3] == 0].any()
        for zero in (fn(m, d, torch.zeros_like(w)), fn(m, torch.zeros_like(d), w)):
            assert not zero.any() and forecast(mass, zero.numpy()) == empty
        outputs["balanced_" + k] = {
            "matrix": w.tolist(),
            "loss": loss,
            "s": s.tolist(),
            **forecast(mass, s.numpy()),
        }
    frozen = b.fresh.read(direct.PATH)
    assert digest(frozen) == old.FROZEN
    for name, v in frozen["outputs"].items():
        outputs["transfer_" + name] = forecast(mass, v["s"])
    models = {}
    for model in old.MODELS:
        proof = b.fresh.read(root / f"rtm-autoresearch-1041-{model}.json.gz")
        v, meta = old.verify(model, proof)
        assert meta["valid"]
        pred = forecast(mass, v["residual"])
        for k in ("restored", "retracted", "removed", "currentOnly"):
            alt = forecast(mass, v[k])
            ref = pred if k == "restored" else empty
            meta["checks"][k + "Delta"] = max(
                float(np.abs(np.subtract(alt[t], ref[t])).max()) for t in ref
            )
        assert max(meta["checks"].values()) <= 1e-6
        outputs[model] = pred
        models[model] = meta | {"source": digest(proof)}
    return {
        "run": [1200, 1201],
        "source": direct.SOURCE,
        "transfer": old.FROZEN,
        "train": digest(x.tolist()),
        "held": digest(held.tolist()),
        "models": models,
        "base": empty,
        "outputs": outputs,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
