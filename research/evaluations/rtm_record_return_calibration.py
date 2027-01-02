"""R1014–1015. Calibrate return probabilities without looking at held-out phases."""

import argparse
import json

import numpy as np
import rtm_record_reuse as reuse
import torch

task, b, score, digest = reuse.task, reuse.b, reuse.score, reuse.digest
root = reuse.root
PATH = root / "rtm-autoresearch-1015-forecasts.json.gz"
PRIOR = "8ccfbb9f3464568285dcd338297c97fff33b23a33fb9c15d72b35df7fb490a4c"


def features(r, h, kind):
    evidence = torch.logit(r.clamp(1e-6, 1 - 1e-6))
    time = torch.logit(h).expand_as(r)
    return torch.stack(
        [torch.ones_like(r), evidence * (kind != "time"), time * (kind != "evidence")],
        -1,
    )


def fit(r, y, h, kind):
    if kind == "shuffled":
        r = r.reshape(2, 4, 8, 64).roll(1, 2).reshape(64, 64)
    x = features(r, h, kind)
    w = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.03)
    losses = []
    for _ in range(512):
        optimizer.zero_grad(set_to_none=True)
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(x @ w, y)
            + 0.001 * w.square().sum()
        )
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            w[1].clamp_(min=0)
        losses.append(float(loss.detach()))
    assert w.isfinite().all() and np.isfinite(losses).all()
    return w.detach(), losses


def training(doc):
    run = task.data.plan.run
    data, key = run.published()
    assert key == doc["trainSource"]
    rows = []
    for v in run.versions:
        matched = data["entries"][str(v)]["matched"][:16]
        phase = np.asarray([x["phase"] for x in data["audit"][str(v)][:16]])
        rows.extend(phase[matched] >= 3)
    y = torch.tensor(np.stack(rows), dtype=torch.float64)
    assert torch.equal(y[:32], y[32:]) and y.shape == (64, 64)
    h = (1 + y[:32].sum(0)) / 34
    return y, h


def prepare():
    doc, old = task.load()
    ref = b.fresh.read(reuse.PATH)
    assert digest(ref) == PRIOR and ref["source"] == task.DIGEST
    y, h = training(old)
    np.testing.assert_allclose(
        (34 * h.numpy() - 1) / 32, ref["learnedTime"], atol=1e-12, rtol=0
    )
    train = 2 * np.array(doc["train"]["x"])[:64, :, 14:].sum(-1)
    held = torch.tensor(ref["r"], dtype=torch.float64)
    oldpred = b.fresh.read(task.direct.PATH)
    assert digest(oldpred) == ref["forecasts"]
    a = np.asarray(oldpred["outputs"]["bilinear"]["discount"])
    rows = np.array(old["held"]["x"])
    u, v = 4 * rows[..., 7], 4 * rows[..., 15]
    results = {}
    for name in ("calibrated", "evidence", "time", "shuffled"):
        w, losses = fit(torch.from_numpy(train), y, h, name)
        pred = (features(held, h, name) @ w).sigmoid().numpy()
        weight = (1 - pred) * a
        p = (v + weight * (u - v)).clip(0, 1)
        results[name] = {
            "coef": w.tolist(),
            "loss": losses,
            "r": pred.tolist(),
            "weight": weight.tolist(),
            "p": p.tolist(),
        }
    return {"run": 1015, "source": PRIOR, "h": h.tolist(), "outputs": results}


def report():
    row = b.fresh.read(PATH)
    assert row == prepare()
    old = b.fresh.read(reuse.PATH)
    assert digest(old) == PRIOR
    _, key, p, w, y, phase = score.inputs()
    assert key == old["forecasts"]
    for name, path, k, n in [
        ("paired", reuse.paired.PATH, "paired", "1009-contrast"),
        ("state", task.PATH, "recovered", "1011-direct"),
    ]:
        archive = b.fresh.read(path)
        assert (
            digest(archive)
            == json.loads((root / f"rtm-autoresearch-{n}.json").read_bytes())[
                "forecasts"
            ]
        )
        p[name] = np.asarray(archive["outputs"][k]["predictions"])
        w[name] = np.asarray(archive["outputs"][k]["discount"])
    estimates = {"original": np.asarray(old["r"])}
    for name, record in (old["outputs"] | row["outputs"]).items():
        p[name] = np.asarray(record["p"])
        w[name] = np.asarray(record["weight"])
        if "r" in record:
            estimates[name] = np.asarray(record["r"])
    _, visible = reuse.paired.gap.visibility(phase)
    for v in (*p.values(), *estimates.values()):
        np.testing.assert_allclose(
            v[..., 0, :][~visible], v[..., 1, :][~visible], atol=1e-12, rtol=0
        )
    identification = reuse.identify(estimates["calibrated"], phase)
    identification["run"] = 1014
    identification["comparisons"] = {
        k: {
            "brier": float(((v - (phase >= 3)) ** 2).mean()),
            "auc": reuse.rank(v, phase >= 3)["auc"],
        }
        for k, v in estimates.items()
    }
    identification["coefficients"] = {k: v["coef"] for k, v in row["outputs"].items()}
    identification["pass"] = identification["pass"] and all(
        identification["brier"] < v["brier"]
        for k, v in identification["comparisons"].items()
        if k != "calibrated"
    )
    result = score.evaluate(p, w, y, phase, "calibrated")
    previous = json.loads((root / "rtm-autoresearch-1013-reuse.json").read_bytes())
    assert previous["forecasts"] == PRIOR
    assert all(result["brier"][k] == v for k, v in previous["brier"].items())
    return {
        "run": 1015,
        "forecasts": digest(row),
        "heldTargets": 8192,
        "newTargets": 0,
        "identification": identification,
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        row = prepare()
        b.fresh.write(PATH, row)
        print(digest(row), [v["coef"] for v in row["outputs"].values()])
    else:
        b.decoder.print_report(report())
