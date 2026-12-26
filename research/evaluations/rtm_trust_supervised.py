"""R1203–04. Factor the reliability of new evidence out of conditional cause learning."""

import numpy as np
import rtm_trust_balance_score as before
import torch

study, root, b = before.study, before.root, before.b
PATH = root / "rtm-autoresearch-1203-forecasts.json.gz"


def features(rows):
    x, z = study.encode(rows)
    pairs = x.reshape(-1, 2, 4, 2)
    live = pairs[:, :, 1:3].sum((2, 3))
    a = live[:, 1]
    post = pairs[:, 1, 3].sum(1)
    gate = np.divide(a, a + post, out=np.zeros_like(a), where=a + post > 0)
    norm = pairs.copy()
    valid = a > 0
    norm[valid] = 0
    norm[valid, :, 1:3] = pairs[valid, :, 1:3] / (2 * live[valid, :, None, None])
    np.testing.assert_allclose(norm.sum((2, 3)), 0.5, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(norm[z[:, 3] == 0, 0], norm[z[:, 3] == 0, 1])
    return (x, norm.reshape(-1, 16)), z, gate


def train(data, phase, source, held, name):
    normalize = name != "raw" and name != "raw_gate"
    gated = name not in ("raw", "norm")
    reverse = name == "reverse"
    fn = study.direct.model.linear if name == "linear" else study.direct.model.bilinear

    def inputs(block):
        xs, z, g = block
        m, d, _ = study.fit.inputs(xs[int(normalize)], "cpu", reverse)
        return (
            m,
            d,
            torch.tensor(z, dtype=torch.float32),
            torch.tensor(g if gated else np.ones_like(g), dtype=torch.float32),
        )

    m, d, z, h = inputs(source)
    y = torch.tensor(data["train"]["y"], dtype=torch.float32).reshape(-1)
    active = torch.tensor(np.isin(phase, [1, 2]))
    rule = torch.tensor(phase == 1, dtype=torch.float32)
    assert len(y) == len(m) == len(rule) == 8192 and int(active.sum()) == 862
    w = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    history = []
    for ids in torch.tensor(data["order"]):
        opt.zero_grad(set_to_none=True)
        s = (fn(m[ids], d[ids], w).sigmoid() - 0.5) * h[ids]
        p, r = study.combine(z[ids], s)
        loss = (
            (p - y[ids]).square().mean()
            if name == "tool"
            else ((r - rule[ids]).square() * active[ids]).mean()
        )
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        history.append(float(loss.detach()))
    w = w.detach()
    m, d, z, h = inputs(held)
    s = fn(m, d, w).sigmoid() - 0.5
    assert w.isfinite().all() and w.norm() > 0 and not s[::64].any()
    assert (
        not fn(m, d, torch.zeros_like(w)).any()
        and not fn(m, torch.zeros_like(d), w).any()
    )
    change = s.numpy() * (held[2] if gated else 1)
    assert not change[held[1][:, 3] == 0].any()
    return {
        "matrix": w.tolist(),
        "loss": history,
        "s": s.tolist(),
        **study.forecast(held[1], change),
    }


def prepare():
    data = study.source()
    _, phase, key = study.direct.data.source.prior.teacher.pairing()
    assert key == data["training"]
    phase = phase.ravel()
    first = features(data["train"]["x"])
    held = features(data["held"]["x"])
    _, mass, g = held
    out = {}
    for k in ("raw", "norm", "raw_gate", "norm_gate", "linear", "reverse", "tool"):
        out["cause_" + k] = train(data, phase, first, held, k)
    prev = b.fresh.read(study.PATH)
    assert study.digest(prev) == before.LOCK
    frozen = b.fresh.read(study.direct.PATH)
    assert study.digest(frozen) == study.old.FROZEN
    for k, v in frozen["outputs"].items():
        out["gated_" + k] = study.forecast(mass, g * v["s"])
    empty = prev["base"]
    checks = {}
    for model in study.old.MODELS:
        doc = b.fresh.read(root / f"rtm-autoresearch-1041-{model}.json.gz")
        assert study.digest(doc) == prev["models"][model]["source"]
        values, status = study.old.verify(model, doc)
        assert status["valid"]
        pred = study.forecast(mass, g * values["residual"])
        out["gated_" + model] = pred
        diffs = {}
        for k in ("removed", "retracted", "restored", "currentOnly"):
            alt = study.forecast(mass, g * values[k])
            ref = pred if k == "restored" else empty
            diffs[k] = max(
                float(np.abs(np.subtract(alt[t], ref[t])).max()) for t in ref
            )
        assert max(diffs.values()) <= 1e-6
        checks[model] = diffs
    return {
        "run": [1203, 1204],
        "source": before.LOCK,
        "supervision": study.digest(phase.tolist()),
        "gate": g.tolist(),
        "checks": checks,
        "outputs": out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    raw = prepare()
    b.fresh.write(PATH, raw)
    print(study.digest(raw))
