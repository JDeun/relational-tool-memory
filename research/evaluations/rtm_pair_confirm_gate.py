"""R852. Use the signed bit of the inspected record to allow learned corrections."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_anchored as anchored
import rtm_pair_confirm_trial as protocol

trial, b, study = protocol.trial, protocol.b, protocol.study
PATH = protocol.ROOT / "rtm-autoresearch-852-forecasts.json.gz"


def predictions(s):
    match = anchored.origins(s["batch"]["sets"])
    assert match.sum() == 512
    pred = {k: np.asarray(v) for k, v in s["direct"].items()}
    for model in trial.MODELS:
        pred[model] = np.array(s["models"][model]["predictions"]["anchored"])
    for name in ("linear", "bilinear", *trial.MODELS):
        pred[name + "Gate"] = np.where(match, pred[name], pred["base"])
    return {k: p.tolist() for k, p in pred.items()}


def freeze():
    s, key = protocol.published()
    artifact = {
        "parent": key,
        "predictions": predictions(s),
        "code": b.decoder.sha256_file(Path(__file__)),
        "origins": b.decoder.sha256_file(Path(anchored.__file__)),
    }
    b.fresh.write(PATH, artifact)
    b.decoder.print_report(
        {"commitment": protocol.digest(artifact), "parent": key, "sha256": b.decoder.sha256_file(PATH)}
    )


def score(y, novel, pred):
    loss = {k: (np.asarray(v).reshape(y.shape) - y) ** 2 for k, v in pred.items()}
    brier = {k: float(v.mean()) for k, v in loss.items()}
    controls = ("base", "linear", "bilinear", "linearGate", "bilinearGate")
    models = {}
    for m in trial.MODELS:
        gate = m + "Gate"
        gains = {k: brier[k] - brier[gate] for k in (m, *controls)}
        blocks = (loss["bilinearGate"] - loss[gate]).reshape(4, 4, -1).mean(-1)
        bounds = anchored.audit.bootstrap(blocks)
        unseen = float((loss["base"] - loss[gate])[novel].mean())
        passed = gains[m] >= 0.0001 and min(gains[k] for k in controls) >= 0.0005 and bounds[0] > 0 and unseen >= 0
        models[m] = {"gain": gains, "bounds": bounds, "novelVsBase": unseen, "pass": passed}
    return {"brier": brier, "models": models, "pass": all(r["pass"] for r in models.values())}


def audit():
    s, key = protocol.published()
    artifact = b.fresh.read(PATH)
    ref = json.loads((protocol.ROOT / "rtm-autoresearch-852-commitment.json").read_bytes())
    assert protocol.digest(artifact) == ref["commitment"] and b.decoder.sha256_file(PATH) == ref["sha256"]
    assert key == ref["parent"] == artifact["parent"] and artifact["code"] == b.decoder.sha256_file(Path(__file__))
    assert artifact["origins"] == b.decoder.sha256_file(Path(anchored.__file__))
    assert predictions(s) == artifact["predictions"]
    labels = []
    for v in trial.COHORTS:
        result = b.fresh.read(protocol.outcome_path(v))
        assert result["seal"] == key and result["run"] == v
        with trial.active(v):
            labels.append(study.run.outcomes(result | {"sealed": s["entries"][str(v)]})[:, :8])
    novel = np.array([r["novel"] for r in s["batch"]["sets"]], bool)
    b.decoder.print_report(
        {
            "run": 852,
            "commitment": ref["commitment"],
            "newTargets": 0,
            "heldTargets": 1024,
            **score(np.stack(labels), novel, artifact["predictions"]),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    if p.parse_args().freeze:
        freeze()
    else:
        audit()
