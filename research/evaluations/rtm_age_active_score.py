"""R1055–56. Independent active-state and tool checks with a common comparison set."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_age_active_direct as direct
import rtm_age_evidence as evidence
import torch

train, b, root = direct.train, direct.b, direct.root
score = evidence.score
MODELS = evidence.fixed.MODELS
FROZEN = "6868830d4030a0eb54eac1662dad5222d38ecb256e7f13443ec8d5b4264fa51d"


def verify(model, proof):
    assert proof["run"] == 1056 and proof["model"] == model
    assert proof["inputs"] == train.DIGEST
    assert (
        proof["report"]
        == b.fresh.read(root / f"rtm-autoresearch-903-{model}.json.gz")["report"]
    )
    w = np.asarray(proof["matrix"])
    assert w.shape == (8, 8) and np.isfinite(w).all()
    assert (
        len(proof["trainingLoss"]) == 512 and np.isfinite(proof["trainingLoss"]).all()
    )
    x = {k: np.asarray(v) for k, v in proof["predictions"].items()}
    assert all(v.shape == (12288,) and np.isfinite(v).all() for v in x.values())
    assert all(
        0 <= x[k].min() <= x[k].max() <= 1
        for k in ("prior", "withdrawn", "frozen", "learned")
    )
    np.testing.assert_allclose(
        x["learned"] - x["frozen"], x["residual"], rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        x["withdrawn"] - x["prior"], x["retracted"], rtol=0, atol=1e-7
    )
    checks = {
        k: float(proof[k]) for k in ("same", "withdraw", "restore", "remove", "first")
    }
    checks.update(
        {k: float(np.abs(x[k]).max()) for k in ("currentOnly", "removed", "retracted")}
    )
    checks["firstResidual"] = float(np.abs(x["residual"][::64]).max())
    checks["replay"] = float(np.abs(x["residual"] - x["restored"]).max())
    assert all(v >= 0 and np.isfinite(v) for v in checks.values())
    ordinary = list(proof["ordinary"].values())
    clean = sum(v["cases"] for v in ordinary) == 612 and all(
        v["maxLogitDelta"] == 0 for v in ordinary
    )
    return x, {
        "checks": checks,
        "ordinary": clean,
        "valid": clean and bool(np.linalg.norm(w) > 0) and max(checks.values()) <= 1e-6,
        **{k: proof[k] for k in ("trainSeconds", "readSeconds", "peakBytes")},
    }


def controls():
    doc = b.fresh.read(direct.PATH)
    assert direct.digest(doc) == FROZEN and doc == direct.prepare()
    alerts = b.fresh.read(evidence.PATH)
    ref = json.loads((root / "rtm-autoresearch-1043-evidence.json").read_bytes())
    assert direct.digest(alerts) == ref["forecasts"]
    values, key = evidence.fixed.direct.controls()
    assert key == evidence.fixed.FROZEN
    inputs = score.controls()
    for name, p in values.items():
        for k, flag in alerts["outputs"][name]["choices"].items():
            p[k] = np.where(flag, p["age_both"], p["low_learned"])
        prev, y, _ = inputs[name]
        assert {
            k: float(((pred - y) ** 2).mean()) for k, pred in (prev | p).items()
        } == ref[name]["brier"]
        p.update({k: np.asarray(v["tool"][name]) for k, v in doc["outputs"].items()})
    return doc, inputs, values


def assess(inputs, values, doc, name, added=None):
    forecasts = doc["outputs"].copy()
    p = {k: v.copy() for k, v in values.items()}
    if added is not None:
        forecasts[name] = added
        for k, arms in p.items():
            arms[name] = np.asarray(added["tool"][k])
    outcome = score.evaluate(inputs, p, name, "age_both")
    active = {}
    for k, (_, _, phase) in inputs.items():
        y = np.isin(phase, [1, 2]).astype(float)
        ref = np.asarray(doc["base"]["active"][k])
        old = (ref - y) ** 2
        rows = {}
        for j, z in forecasts.items():
            pred = np.asarray(z["active"][k])
            assert pred.shape == y.shape and pred.min() >= 0 and pred.max() <= 1
            loss = (pred - y) ** 2
            gain = old - loss
            family = np.moveaxis(gain, int(k == "pairs"), 0).reshape(4, -1).mean(1)
            rows[j] = {
                "brier": float(loss.mean()),
                "gain": float(gain.mean()),
                "families": family.tolist(),
                "phases": [float(gain[phase == i].mean()) for i in range(5)],
                "pass": bool(gain.mean() >= 0.0005 and min(family) > 0),
            }
        active[k] = {"baseline": float(old.mean()), "arms": rows}
    return {
        "active": active,
        "tool": outcome,
        "pass": outcome["pass"]
        and all(row["arms"][name]["pass"] for row in active.values()),
    }


def report(folder=None):
    doc, inputs, values = controls()
    base = {
        "forecasts": FROZEN,
        "source": train.DIGEST,
        "heldTargets": 12288,
        "newTargets": 0,
    }
    if folder is None:
        return {"run": 1055, **base, **assess(inputs, values, doc, "live_bilinear")}
    rows = direct.inputs()["held"]["x"]
    models = {}
    for model in MODELS:
        path = folder / f"r1056-{model}.json.gz"
        raw, meta = verify(model, b.fresh.read(path))
        forecast = direct.predict(rows, raw["residual"])
        for control in ("removed", "retracted", "currentOnly", "restored"):
            replay = direct.predict(rows, raw[control])
            expected = forecast if control == "restored" else doc["base"]
            diff = max(
                float(np.abs(np.asarray(pred) - expected[metric][k]).max())
                for metric, panels in replay.items()
                for k, pred in panels.items()
            )
            meta["checks"][control + "Forecast"] = diff
            meta["valid"] = meta["valid"] and diff <= 1e-6
        outcome = assess(inputs, values, doc, model, forecast)
        models[model] = (
            outcome
            | meta
            | {
                "sha256": b.decoder.sha256_file(path),
                "pass": meta["valid"] and outcome["pass"],
            }
        )
    return {
        "run": 1056,
        **base,
        "models": models,
        "pass": all(v["pass"] for v in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    b.decoder.print_report(report(parser.parse_args().folder))
