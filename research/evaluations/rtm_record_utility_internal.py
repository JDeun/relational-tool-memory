"""R1034. Use the sign of R1007 and matched direct signals for binary trust decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_record_utility_invariant as invariant
import torch

task = invariant.early.task
internal, b, digest = task.internal, task.b, task.digest
root = task.pairs.root
SOURCE = "eae4705c1db99b96d94804b93c74d30a37c0896e27961eff5c0c6a56c2156e00"


def select(signal, alpha, positive=True):
    s = np.asarray(signal).reshape(alpha.shape)
    assert np.isfinite(s).all()
    return alpha * ((s > 0) if positive else (s < 0))


def agreement(weights, gain):
    denom = np.abs(gain).sum()
    assert denom > 0
    return float((np.abs(gain) * ((weights > 0) == (gain > 0))).sum() / denom)


def controls():
    data, p, w, r, y, phase = task.controls()
    for file, expected in [
        (invariant.early.PATH, invariant.task.bound.SOURCE),
        (invariant.task.PATH, invariant.SOURCE),
        (invariant.PATH, SOURCE),
    ]:
        doc = b.fresh.read(file)
        assert digest(doc) == expected
        decisions = doc.get("outputs", doc)["pairs"]
        invariant.early.expand(p, decisions)
        w.update({k: np.asarray(v) for k, v in decisions.items()})
    prior = json.loads((root / "rtm-autoresearch-1033-invariant.json").read_bytes())
    assert prior["forecasts"] == SOURCE
    for k, err in prior["pairs"]["brier"].items():
        assert float(((p[k] - y) ** 2).mean()) == err
    direct = b.fresh.read(internal.direct.PATH)
    assert digest(direct) == task.pairs.prior.study.BILINEAR
    choices = {}
    for name, row in direct["outputs"].items():
        for side in (True, False):
            k = ("pos_" if side else "neg_") + name
            choices[k] = select(row["signal"], w["conditional"], side)
    invariant.early.expand(p, choices)
    w.update(choices)
    return data, p, w, r, y, phase


def report(folder):
    data, p, w, r, y, phase = controls()
    checks = internal.report(folder)
    _, visible = task.pairs.cal.reuse.paired.gap.visibility(phase)
    gain = invariant.task.benefit(p["conditional"], p["apply"], y)
    models = {}
    for model, ref in checks["models"].items():
        path = folder / f"r1007-{model}.json.gz"
        assert b.decoder.sha256_file(path) == ref["sha256"]
        signals, _ = internal.verify(model, b.fresh.read(path))
        base = w["conditional"]
        choices = {
            k: select(signals[k], base)
            for k in ("residual", "restored", "removed", "currentOnly", "retracted")
        }
        choices["opposite"] = select(signals["residual"], base, False)
        controls_match = all(
            not choices[k].any() for k in ("removed", "currentOnly", "retracted")
        )
        restored = np.array_equal(choices["residual"], choices["restored"])
        raw, a = internal.direct.predict(data["held"]["x"], signals["residual"])
        old, u = task.old.apply(p["apply"], p["ignore"], a, r["calibrated"])
        adjusted, amount = task.combine(
            base, signals["residual"], p["apply"], p["ignore"]
        )
        preds = p | {"raw": raw, "old_return": old, "adjusted_internal": adjusted}
        weights = w | {"raw": a, "old_return": u, "adjusted_internal": amount}
        added = {model: choices["residual"], "internal_opposite": choices["opposite"]}
        assert not added.keys() & (preds.keys() | weights.keys())
        assert len(preds) == len(p) + 3
        invariant.early.expand(preds, added)
        assert len(preds) == len(p) + 5
        weights.update(added)
        drift = max(
            float(np.abs(v[..., 0, :][~visible] - v[..., 1, :][~visible]).max())
            for v in (preds[model], weights[model])
        )
        valid = ref["valid"] and restored and controls_match and drift <= 1e-12
        row = task.old.score.evaluate(preds, weights, y, phase, model)
        weighted = {
            k: agreement(v, gain)
            for k, v in weights.items()
            if k.startswith(("pos_", "neg_")) or k in added
        }
        models[model] = row | {
            "pass": bool(row["pass"] and valid),
            "valid": bool(valid),
            "restored": restored,
            "removed": controls_match,
            "drift": drift,
            "weightedAgreement": weighted,
            "sha256": ref["sha256"],
        }
    return {
        "run": 1034,
        "newTargets": 0,
        "heldTargets": 8192,
        "source": SOURCE,
        "original": digest(checks),
        "models": models,
        "pass": all(v["pass"] for v in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, type=Path)
    b.decoder.print_report(report(parser.parse_args().folder))
