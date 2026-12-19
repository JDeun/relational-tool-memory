"""R1024. Retain previous peak evidence for a past episode in one scalar."""

import argparse

import numpy as np
import rtm_record_trajectory_inputs as inputs
import torch

prior, b, digest = inputs.prior, inputs.b, inputs.digest
root, cal = prior.root, prior.cal
PATH = root / "rtm-autoresearch-1024-forecasts.json.gz"
STATES = "0b7db1d55d46ff577ea24a984d08ec3b35a96e6e96a1133aa43d029f217d7737"
MIXED = "18a87ce6a3bfb24361f7b9402c78c23928e3d02b16d32d5a79af289386fbbb68"


def history(active, kind):
    past = torch.zeros_like(active)
    past[..., 1:] = active[..., :-1]
    if kind == "current":
        return active
    if kind == "lag":
        return past
    if kind == "off":
        return torch.full_like(active, 0.5)
    assert kind in ("peak", "rotated")
    peak = past.cummax(-1).values
    if kind == "rotated":
        peak = peak.reshape(2, 2, 4, 8, 64).roll(1, 3).reshape(128, 64)
    return peak


def features(state, h, kind):
    mass = state[..., 1, :, :].sum(-1)
    r = mass[..., 3]
    active = mass[..., 1:3].sum(-1)
    x = cal.features(r, h, "calibrated")
    a = history(active, kind)
    return torch.cat([x, a.clamp(1e-6, 1 - 1e-6).logit().unsqueeze(-1)], -1)


def fit(x, y):
    w = torch.zeros(x.size(-1), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.03)
    losses = []
    for _ in range(512):
        opt.zero_grad(set_to_none=True)
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(x @ w, y)
            + 0.001 * w.square().sum()
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            w[1].clamp_(min=0)
        losses.append(float(loss.detach()))
    assert w.isfinite().all() and np.isfinite(losses).all()
    return w.detach(), losses


def states():
    raw = b.fresh.read(inputs.PATH)
    assert digest(raw) == STATES
    doc = b.fresh.read(cal.task.data.PATH)
    assert digest(doc) == cal.task.DIGEST
    train = (
        torch.tensor(doc["train"]["x"], dtype=torch.float64).reshape(128, 64, 2, 4, 2)
        * 2
    )
    held = torch.tensor(raw["states"], dtype=torch.float64)
    return train, held


def base():
    reference = prior.source()
    mixed = b.fresh.read(prior.PATH)
    assert digest(mixed) == MIXED
    r = {k: np.array(v) for k, v in reference["forecasts"].items()}
    p = {k: np.array(v) for k, v in reference["outcome"].items()}
    for k, v in mixed["outputs"].items():
        r[k], p[k] = np.array(v["r"]), np.array(v["p"])
    return r, p


def prepare():
    tr, held = states()
    r, y, h = prior.training()
    torch.testing.assert_close(tr[..., 1, 3, :].sum(-1), r, atol=1e-12, rtol=0)
    ref, p = base()
    outputs = {}
    for name in ("peak", "rotated", "current", "lag", "off"):
        w, loss = fit(features(tr, h, name), y)
        x = features(held, h, "peak" if name == "rotated" else name)
        pred = (x @ w).sigmoid().numpy()
        z = p["apply"] + (1 - pred) * (p["bilinear"] - p["apply"])
        if name == "off":
            np.testing.assert_allclose(
                pred, ref["mixed_calibrated"], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(z, p["mixed_calibrated"], atol=1e-12, rtol=0)
        outputs[name] = {
            "r": pred.tolist(),
            "p": z.tolist(),
            "loss": loss,
            "coef": w.tolist(),
        }
    return {"run": 1024, "source": STATES, "previous": MIXED, "outputs": outputs}


def report():
    doc = b.fresh.read(PATH)
    assert doc == prepare()
    r, p = base()
    for k, v in doc["outputs"].items():
        r[k], p[k] = np.array(v["r"]), np.array(v["p"])
    y, phase = prior.targets()
    res = prior.identify(r, phase, "peak")
    gain = (r["mixed_calibrated"] - (phase >= 3)) ** 2 - (r["peak"] - (phase >= 3)) ** 2
    res["bounds"]["mixed_calibrated"] = prior.interval(gain)
    res["pass"] = res["pass"] and res["bounds"]["mixed_calibrated"][0] > 0
    return {
        "run": 1024,
        "forecasts": digest(doc),
        "heldTargets": 4096,
        "newTargets": 0,
        "identification": res,
        **prior.outcome(p, y, phase, "peak"),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        row = prepare()
        b.fresh.write(PATH, row)
        print(digest(row))
    else:
        b.decoder.print_report(report())
