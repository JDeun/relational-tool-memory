"""R797. Paired Brier bound at a hidden, equiprobable switch or continuation."""

import json
from pathlib import Path

import numpy as np
import rtm_notice_prospective as study
import torch

ROOT = Path("research/results")
b, trial = study.b, study.trial


def read():
    arc = b.fresh.read(ROOT / "rtm-autoresearch-795-notice-evidence.json.gz")
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    study.verify(arc, weights)
    ref = json.loads((ROOT / "rtm-autoresearch-795-notice.json").read_bytes())
    assert arc["seal"] == ref["seal"]
    data = arc["sealed"]["data"]
    labels = []
    for run in study.RUNS:
        trial.select_fixture(run)
        for s in data["groups"][str(run)]:
            meta = s["meta"]
            packets = arc["outcomes"][meta["name"]]
            labels.append(
                [
                    trial.verified_outcome(meta, row, p, arc["seal"], s["split"])
                    for row, p in zip(s["rows"], packets, strict=True)
                ]
            )
    return np.array(data["traces"]), np.asarray(labels), ref


def excess(p, q, y):
    m = (p + q) / 2
    half = ((p - y) ** 2 + (q - y) ** 2) / 2
    neutral = (m - y) ** 2
    variance = (p - q) ** 2 / 4
    residual = float(np.max(abs(half - neutral - variance)))
    assert residual <= 1e-12
    return {
        "meanLoss": float(half.mean()),
        "marginalLoss": float(neutral.mean()),
        "irreducibleVsMarginal": float(variance.mean()),
        "maxResidual": residual,
    }


def study_first(x, y, ref):
    order, swap, u, relative, rates = study.schedules()
    panel = x[order, swap.astype(int)]
    active = relative == 0
    a, c, d, r = np.moveaxis(panel[active][:, :8], -1, 0)
    label = y[order[active], :8]
    ignore = float(((d - label) ** 2).mean())
    final = panel[:, :, -1, 3]
    results = {}
    for name in ("drop", "recovery"):
        rate = rates[name]
        match = (u < rate) ^ swap
        alt = match.copy()
        alt[active] = ~alt[active]
        h = study.method.learn(np.where(match, final, 1 - final))
        other = study.method.learn(np.where(alt, final, 1 - final))
        row = {}
        for k, v in {"fixed": np.full_like(final, 0.9), **h}.items():
            if k in other:
                np.testing.assert_array_equal(v[relative <= 0], other[k][relative <= 0])
            prior = np.where(match[active], v[active], 1 - v[active])[:, None]
            p, q = [c + (a - c) * study.method.trial.cue.update(r, t) for t in (prior, 1 - prior)]
            switched, held = [float(((pred - label) ** 2).mean()) for pred in (p, q)]
            assert abs(switched - ref["scenarios"][name]["first"]["brier"][k]) < 1e-12
            row[k] = excess(p, q, label) | {
                "switchLoss": switched,
                "holdLoss": held,
                "switchCost": switched - ignore,
                "holdCost": held - ignore,
                "pairedCost": (switched + held) / 2 - ignore,
            }
        results[name] = row
    return {"run": 797, "newTargets": 0, "source": ref["seal"], "ignore": ignore, "directions": results}


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(study_first(*read()))
