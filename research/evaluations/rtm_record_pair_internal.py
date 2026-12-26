"""R1007. Check record withdrawal and compare frozen-LM and direct discount policies."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_record_pair_score as score
import rtm_record_pair_train as train
import torch

direct, b = score.direct, score.b
MODELS = ("olmo-1b", "qwen-2b", "gemma-e2b")


def verify(model, proof):
    assert proof["run"] == 1007 and proof["model"] == model
    assert proof["inputs"] == train.DIGEST == direct.DIGEST
    assert (
        proof["report"]
        == b.fresh.read(direct.root / f"rtm-autoresearch-903-{model}.json.gz")["report"]
    )
    w = np.asarray(proof["matrix"])
    assert w.shape == (8, 8) and np.isfinite(w).all()
    assert (
        len(proof["trainingLoss"]) == 512 and np.isfinite(proof["trainingLoss"]).all()
    )
    x = {k: np.asarray(v) for k, v in proof["predictions"].items()}
    assert all(v.shape == (8192,) and np.isfinite(v).all() for v in x.values())
    assert all(
        0 <= x[n].min() <= x[n].max() <= 1
        for n in ("prior", "withdrawn", "learned", "frozen")
    )
    np.testing.assert_allclose(
        x["learned"] - x["frozen"], x["residual"], atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(
        x["withdrawn"] - x["prior"], x["retracted"], atol=1e-7, rtol=0
    )
    controls = {k: float(proof[k]) for k in ("same", "withdraw", "restore", "remove")}
    controls.update(
        {k: float(np.abs(x[k]).max()) for k in ("currentOnly", "removed", "retracted")}
    )
    controls["replay"] = float(np.max(abs(x["residual"] - x["restored"])))
    assert all(np.isfinite(v) and v >= 0 for v in controls.values())
    ordinary = list(proof["ordinary"].values())
    clean = sum(v["cases"] for v in ordinary) == 612 and all(
        v["maxLogitDelta"] == 0 for v in ordinary
    )
    valid = clean and max(controls.values()) <= 1e-6 and bool(np.linalg.norm(w) > 0)
    return x, {
        "valid": valid,
        "checks": controls,
        "ordinary": clean,
        **{k: proof[k] for k in ("trainSeconds", "readSeconds", "peakBytes")},
    }


def report(folder):
    data, key, forecasts, weights, y, phase = score.inputs()
    ref = json.loads((direct.root / "rtm-autoresearch-1006-direct.json").read_bytes())
    assert key == ref["forecasts"] and ref["input"] == train.DIGEST
    rows = data["held"]["x"]
    models = {}
    for model in MODELS:
        path = folder / f"r1007-{model}.json.gz"
        x, meta = verify(model, b.fresh.read(path))
        pred, alpha = direct.predict(rows, x["residual"])
        for k in ("removed", "currentOnly", "retracted", "restored"):
            p, _ = direct.predict(rows, x[k])
            reference = pred if k == "restored" else forecasts["soft"]
            meta["checks"][k + "Prediction"] = float(np.abs(p - reference).max())
        meta["valid"] = meta["valid"] and max(meta["checks"].values()) <= 1e-6
        row = score.evaluate(
            forecasts | {model: pred}, weights | {model: alpha}, y, phase, model
        )
        assert all(row["brier"][k] == ref["brier"][k] for k in forecasts)
        models[model] = (
            row
            | meta
            | {
                "sha256": b.decoder.sha256_file(path),
                "pass": row["pass"] and meta["valid"],
            }
        )
    return {
        "run": 1007,
        "forecasts": key,
        "input": train.DIGEST,
        "models": models,
        "newTargets": 0,
        "heldTargets": 8192,
        "pass": all(r["pass"] for r in models.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    b.decoder.print_report(report(parser.parse_args().folder))
