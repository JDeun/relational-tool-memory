"""R1057. Training-only stage labels for reweighting excess live-state errors."""

import argparse

import numpy as np
import rtm_age_active_score as earlier
import torch

direct, b, root = earlier.direct, earlier.b, earlier.root
fit, digest = direct.fit, direct.digest
PATH = root / "rtm-autoresearch-1057-forecasts.json.gz"
KEY = "phase_robust"


def optimize(m, d, z, y, order, phase, name):
    group = y.long() if name == "binary" else phase
    prob = torch.bincount(group).double() / len(group)
    assert (prob > 0).all() and len(prob) == (2 if name == "binary" else 5)
    logits = prob.log() if name in ("empirical", "warm") else torch.zeros_like(prob)
    w = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    base = (fit.combine(z, torch.zeros_like(y)) - y).square()
    trace = []
    for ids in order:
        opt.zero_grad(set_to_none=True)
        s = direct.model.bilinear(m[ids], d[ids], w).sigmoid() - 0.5
        err = (fit.combine(z[ids], s) - y[ids]).square() - base[ids]
        per = torch.zeros_like(prob).scatter_add(0, group[ids], err.double()) / (
            len(ids) * prob
        )
        weight = logits.softmax(0)
        loss = per @ weight
        if name == "empirical":
            torch.testing.assert_close(loss, err.double().mean(), rtol=0, atol=1e-12)
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        if name in ("robust", "warm"):
            logits += 2 * per.detach()
        trace.append({"weights": weight.tolist(), "excess": per.detach().tolist()})
    return w.detach(), trace


def prepare():
    data = direct.inputs()
    prev = b.fresh.read(direct.PATH)
    assert digest(prev) == earlier.FROZEN
    _, phase, key = direct.data.data.source.prior.teacher.pairing()
    old = b.fresh.read(direct.old.data.PATH)
    assert digest(old) == direct.old.SOURCE and key == old["training"]
    phase = torch.tensor(phase, dtype=torch.int64).reshape(-1)
    y = torch.tensor(data["train"]["y"], dtype=torch.float32).reshape(-1)
    torch.testing.assert_close(y, ((phase == 1) | (phase == 2)).float())
    order = torch.tensor(data["order"])
    m, d, z = fit.inputs(data["train"]["x"], "cpu")
    rows = data["held"]["x"]
    h, t, _ = fit.inputs(rows, "cpu")
    records = {}
    for name in ("robust", "uniform", "binary", "empirical", "warm"):
        w, trace = optimize(m, d, fit.classify(z), y, order, phase, name)
        s = direct.model.bilinear(h, t, w).sigmoid() - 0.5
        assert not s[::64].any()
        if name == "empirical":
            ref = prev["outputs"]["live_bilinear"]
            np.testing.assert_allclose(w.numpy(), ref["matrix"], atol=1e-6, rtol=0)
            np.testing.assert_allclose(s.numpy(), ref["signal"], atol=1e-6, rtol=0)
        records["phase_" + name] = {
            "matrix": w.tolist(),
            "history": trace,
            "signal": s.tolist(),
            **direct.predict(rows, s.numpy()),
        }
    return {
        "run": 1057,
        "source": earlier.FROZEN,
        "labels": key,
        "counts": torch.bincount(phase).tolist(),
        "outputs": records,
    }


def report():
    row = b.fresh.read(PATH)
    assert row == prepare()
    doc, inputs, values = earlier.controls()
    doc["outputs"].update(row["outputs"])
    for name, p in values.items():
        p.update({k: np.asarray(v["tool"][name]) for k, v in row["outputs"].items()})
    result = earlier.assess(inputs, values, doc, KEY)
    guard = all(
        min(x["arms"][KEY]["phases"][1:3]) >= 0 for x in result["active"].values()
    )
    return {
        "run": 1057,
        "forecasts": digest(row),
        "heldTargets": 12288,
        "newTargets": 0,
        **result,
        "stateGuard": guard,
        "pass": guard and result["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        row = prepare()
        b.fresh.write(PATH, row)
        print(digest(row), row["counts"])
    else:
        b.decoder.print_report(report())
