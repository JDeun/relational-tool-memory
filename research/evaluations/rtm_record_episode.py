"""R1025–26. Separate having changed from having returned after a change."""

import argparse

import numpy as np
import rtm_record_trajectory as hist
import torch

b, root, prior, digest = hist.b, hist.root, hist.prior, hist.digest
PATH = root / "rtm-autoresearch-1026-forecasts.json.gz"
HISTORY = "68286c5ab392a87efaa111f8831ea8db8a51adc03bd085cf54700a51dd2a4461"


def ratio(a, b):
    return torch.where(b > 0, a / torch.where(b > 0, b, 1.0), 0.0)


def features(x, h, mode):
    mass = x[..., 1, :, :].sum(-1)
    _, q, f, r = mass.unbind(-1)
    e = q + f + r
    d = ratio(r, e)
    z = torch.stack([e, d, h.expand_as(e)], -1).clamp(1e-6, 1 - 1e-6).logit()
    if mode == "no_clock":
        z[..., 2] = 0
    if mode == "clock":
        z[..., :2] = 0
    return torch.cat([torch.ones_like(e[..., None]), z], -1), ratio(q, q + f)


def fit(x, y, test):
    w = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.03)
    trace = []
    for _ in range(512):
        opt.zero_grad(set_to_none=True)
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(x @ w, y)
            + 0.001 * w.square().sum()
        )
        loss.backward()
        opt.step()
        trace.append(float(loss.detach()))
    assert w.isfinite().all() and np.isfinite(trace).all()
    return (test @ w.detach()).sigmoid().numpy(), {
        "coef": w.detach().tolist(),
        "loss": trace,
        "n": y.numel(),
    }


def existing():
    r, p = hist.base()
    baseline = b.fresh.read(hist.PATH)
    assert digest(baseline) == HISTORY
    for k, v in baseline["outputs"].items():
        r[k], p[k] = np.asarray(v["r"]), np.asarray(v["p"])
    return r, p


def prepare():
    train, held = hist.states()
    _, y, h = prior.training()
    _, phase, _ = prior.teacher.pairing()
    started = torch.from_numpy(phase.reshape(128, 64) > 0)
    assert not (y.bool() & ~started).any()
    assert (started[:, 1:].int() >= started[:, :-1].int()).all()
    _, p = existing()
    records = {}
    for mode in ("conditional", "unconditional", "no_clock", "clock", "single"):
        x, _ = features(train, h, mode)
        z, fraction = features(held, h, mode)
        if mode == "single":
            r, info = fit(x, y, z)
            records[mode] = {"r": r.tolist(), "fit": info}
            continue
        e, stage1 = fit(x, started.double(), z)
        mask = started if mode != "unconditional" else torch.ones_like(started)
        d, stage2 = fit(x[mask], y[mask], z)
        r = e * d
        a = e * (1 - d) * fraction.numpy()
        assert np.all((a >= 0) & (a + r <= 1 + 1e-12))
        tool = p["apply"] + a * (p["ignore"] - p["apply"])
        reuse = p["apply"] + (1 - r) * (p["bilinear"] - p["apply"])
        records[mode] = {
            "r": r.tolist(),
            "e": e.tolist(),
            "d": d.tolist(),
            "weight": a.tolist(),
            "tool": tool.tolist(),
            "reuse": reuse.tolist(),
            "first": stage1,
            "second": stage2,
        }
    return {"run": 1026, "source": hist.STATES, "prior": HISTORY, "outputs": records}


def report():
    doc = b.fresh.read(PATH)
    assert doc == prepare()
    r, p = existing()
    y, phase = prior.targets()
    key = "conditional"
    stages = {}
    for k, v in doc["outputs"].items():
        r[k] = np.asarray(v["r"])
        if k != "single":
            p[k] = np.asarray(v["tool"])
            p[k + "_reuse"] = np.asarray(v["reuse"])
            started = phase > 0
            stages[k] = {
                "onset": float(((np.array(v["e"]) - started) ** 2).mean()),
                "returnGivenOnset": float(
                    ((np.array(v["d"])[started] - (phase[started] >= 3)) ** 2).mean()
                ),
                "discountByPhase": {
                    n: float(np.array(v["weight"])[phase == i].mean())
                    for i, n in enumerate(prior.audit.check.phases.NAMES)
                },
            }
    ident = prior.identify(r, phase, key)
    gain = (r["mixed_calibrated"] - (phase >= 3)) ** 2 - (r[key] - (phase >= 3)) ** 2
    ident["bounds"]["mixed_calibrated"] = prior.interval(gain)
    ident["pass"] = ident["pass"] and ident["bounds"]["mixed_calibrated"][0] > 0
    return {
        "run": 1026,
        "forecasts": digest(doc),
        "newTargets": 0,
        "heldTargets": 4096,
        "identification": ident | {"run": 1025, "stages": stages},
        **prior.outcome(p, y, phase, key),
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
