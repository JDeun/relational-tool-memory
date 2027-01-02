"""R1243. Score matched cyclic writes against every fixed and learned control."""

import argparse

import numpy as np
import rtm_trust_four_paths as trial
import rtm_trust_observed_score as previous
import torch

DIRECT = "56c9ee8e116059473f80c1df8a1c43b6946b2e0cac8860ef46c57ffc0017aa29"
score, b, earlier = previous.score, trial.b, previous.earlier


def read(model, key):
    raw = b.fresh.read(trial.path(model))
    assert trial.digest(raw) == key and raw == trial.prepare(model)
    return raw


def report(model=None, key=None):
    docs = [read(None, DIRECT)]
    if model:
        docs.append(read(model, key))
    _, _, _, y, phase, controls, stats, _ = previous.inputs()
    baseline = controls["active"]
    outcomes = {}
    metadata = {}
    for doc in docs:
        for k, v in doc["forecasts"].items():
            assert k not in outcomes and k not in controls
            cost, metrics = score.metrics_for(np.asarray(v["joint"]), y, phase)
            outcomes[k] = (cost, metrics)
            if not doc["model"]:
                controls[k] = cost
            metadata[k] = doc["meta"][k]
    results = {}
    compare = earlier.prev.study.compare
    for k, (cost, metrics) in outcomes.items():
        refs = {name: l for name, l in controls.items() if k != name}
        strongest = min(refs, key=lambda key: refs[key].mean())
        checks = {name: compare(ref - cost, True) for name, ref in refs.items()}
        diag = {
            key: stats[key] - metrics[key] for key in ("cause", "fault", "returned")
        }
        results[k] = {
            "scores": metrics,
            "trainGain": metadata[k]["trainingGain"],
            "vsZero": diag,
            "best": strongest,
            "vs": checks,
            "contribution": (
                (baseline - cost).reshape(128, 4, 16).mean((0, 2)) / 4
            ).tolist(),
            "pass": all(v["pass"] for v in checks.values()) and min(diag.values()) >= 0,
        }

    primary = model or "four_bilinear"
    return {
        "run": 1243,
        "direct": DIRECT,
        "model": model,
        "internal": key,
        "pairs": 64,
        "newTargets": 0,
        "primary": primary,
        "results": results,
        "pass": results[primary]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=trial.internal.MODELS)
    parser.add_argument("--internal")
    args = parser.parse_args()
    assert bool(args.model) == bool(args.internal)
    b.decoder.print_report(report(args.model, args.internal))
