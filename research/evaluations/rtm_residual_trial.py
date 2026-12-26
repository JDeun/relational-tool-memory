"""R758: do frozen hidden residuals correct direct forecasts on new examples?"""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regime_trial as regime
import torch

from rtm_model.revision_evidence import digest

b, trial, delayed = regime.b, regime.trial, regime.delayed
ROOT = Path("research/results")
COMMIT = ROOT / "rtm-autoresearch-758-residual-commitment.json"
ARMS = ["raw"] + [model + "/" + mode for model in regime.MODELS for mode in ("aligned", "random")]


def decompose(direct, prediction, labels):
    d = prediction - direct
    v = float(np.mean(d**2))
    cov = float(np.mean((labels - direct) * d))
    alpha = float(np.clip(cov / v, 0, 1)) if v > 0 else 0.0
    best = 2 * alpha * cov - alpha**2 * v
    loss = (labels - direct) ** 2
    for a in (0.0, 0.25, alpha, 1.0):
        gain = float((loss - (labels - (direct + a * d)) ** 2).mean())
        assert abs(gain - (2 * a * cov - a * a * v)) < 1e-12 and gain <= best + 1e-12
    return {"residualProduct": cov, "movement": v, "bestWeight": alpha, "maxGain": best, "fullGain": 2 * cov - v}


def calibration():
    samples = delayed.examples()
    files = [ROOT / f"rtm-autoresearch-751-{name}.json.gz" for name in delayed.probe.MODELS]
    outputs, _ = delayed.forecasts(samples, files)
    y = delayed.labels(samples[256:])
    return {k: decompose(outputs["direct"].numpy(), outputs[k].numpy(), y) for k in ARMS}


def blend(predictions, development):
    p = np.asarray(predictions["direct"])
    return {k: (p + development[k]["bestWeight"] * (np.asarray(predictions[k]) - p)).tolist() for k in ARMS}


def seal(archive):
    assert digest(archive["sealed"]) == archive["seal"]
    pred = archive["sealed"]["predictions"]
    estimates = calibration()
    return {
        "run": 758,
        "source": archive["seal"],
        "development": estimates,
        "forecasts": digest(blend(pred, estimates)),
    }


def audit(archive):
    result = seal(archive)
    assert result == json.loads(COMMIT.read_bytes())
    data = archive["sealed"]["data"]
    predictions = archive["sealed"]["predictions"]
    observations = []
    for test in data["tests"]:
        j, i = test["index"]
        run = regime.RUNS[j // 16]
        trial.select_fixture(run)
        scope = data["groups"][str(run)][j % 16]
        meta = scope["meta"]
        packet = archive["outcomes"][meta["name"]][i]
        observations.append(trial.verified_outcome(meta, scope["rows"][i], packet, archive["seal"], scope["split"]))
    y = np.asarray(observations)
    novel = np.array([t["novel"] for t in data["tests"]])
    direct = np.asarray(predictions["direct"])
    estimates = blend(predictions, result["development"])
    losses = {k: (np.asarray(v) - y) ** 2 for k, v in estimates.items()}
    losses["direct"] = (direct - y) ** 2
    details = {}
    for k in ARMS:
        tests = {ref: delayed.compare(losses[ref] - losses[k], novel) for ref in ("direct", "raw")}
        diagnostic = decompose(direct, np.asarray(predictions[k]), y)
        assert diagnostic["maxGain"] >= tests["direct"]["gain"] - 1e-12
        details[k] = {
            "comparisons": tests,
            "testOracle": diagnostic,
            "advance": k.endswith("/aligned") and all(t["pass"] for t in tests.values()),
        }
    return {
        "run": 758,
        "source": archive["seal"],
        "cases": len(y),
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "results": details,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("seal", "audit"))
    p.add_argument("data", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    archive = b.fresh.read(args.data)
    b.decoder.print_report((seal if args.phase == "seal" else audit)(archive))
