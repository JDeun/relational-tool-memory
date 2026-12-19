"""R1040/1041. Score fixed observations with and without the internal temporal write."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_age_direct as direct
import rtm_age_train as train
import torch

b, root, score = direct.b, direct.root, direct.data.score
MODELS = ("olmo-1b", "qwen-2b", "gemma-e2b")
FROZEN = "a677333a3ba59c69f1bc51bbb01c032ed09c612b29ee3684fed21282ca65ea77"


def verify(model, proof):
    assert proof["run"] == 1041 and proof["model"] == model
    assert proof["inputs"] == train.DIGEST == direct.SOURCE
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


def report(folder=None):
    values, key = direct.controls()
    assert key == FROZEN
    inputs = score.controls()
    base = {
        "source": direct.SOURCE,
        "forecasts": key,
        "heldTargets": 12288,
        "newTargets": 0,
    }
    if folder is None:
        return {
            "run": 1040,
            **base,
            **score.evaluate(inputs, values, "time_bilinear", "age_both"),
        }
    doc = b.fresh.read(direct.data.PATH)
    assert direct.digest(doc) == train.DIGEST
    held = doc["held"]["x"]
    ref = json.loads((root / "rtm-autoresearch-1040-direct.json").read_bytes())
    assert ref["forecasts"] == key
    models = {}
    for model in MODELS:
        path = folder / f"r1041-{model}.json.gz"
        x, meta = verify(model, b.fresh.read(path))
        preds = direct.predict(held, x["residual"])
        extra = {k: v | {model: preds[k]} for k, v in values.items()}
        for control in ("removed", "retracted", "currentOnly", "restored"):
            outputs = direct.predict(held, x[control])
            diff = max(
                float(
                    np.abs(
                        outputs[k]
                        - (preds[k] if control == "restored" else values[k]["age_both"])
                    ).max()
                )
                for k in values
            )
            meta["checks"][control + "Forecast"] = diff
            meta["valid"] = meta["valid"] and diff <= 1e-6
        outcome = score.evaluate(inputs, extra, model, "age_both")
        for k in values:
            assert all(outcome[k]["brier"][n] == v for n, v in ref[k]["brier"].items())
        models[model] = (
            outcome
            | meta
            | {
                "pass": meta["valid"] and outcome["pass"],
                "sha256": b.decoder.sha256_file(path),
            }
        )
    return {
        "run": 1041,
        **base,
        "models": models,
        "pass": all(r["pass"] for r in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    b.decoder.print_report(report(parser.parse_args().folder))
