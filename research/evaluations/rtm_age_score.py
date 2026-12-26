"""R1036. Score the held panels against the frozen R1033 comparison sets."""

import json

import numpy as np
import rtm_age_forecast as forecast
import rtm_record_utility_internal as fixed
import torch

b, root, digest = forecast.b, forecast.root, forecast.digest
early = fixed.invariant.early
pairs, prior = early.pairs, early.prior
SOURCE = "18e9cb0481cb7efd7bd693c503dc7e276787cb87e6bbf2a3162f5641363eae2b"


def controls():
    ref = json.loads((root / "rtm-autoresearch-1033-invariant.json").read_bytes())
    assert ref["forecasts"] == fixed.SOURCE
    _, p, _, _, y, phase = fixed.controls()
    p = {k: p[k] for k in ref["pairs"]["brier"]}
    _, mixed = early.episode.existing()
    episode = b.fresh.read(early.episode.PATH)
    assert digest(episode) == pairs.SOURCE
    for k, v in episode["outputs"].items():
        if k != "single":
            mixed[k] = np.array(v["tool"])
            mixed[k + "_reuse"] = np.array(v["reuse"])
    for file, expected in (
        (early.PATH, fixed.invariant.task.bound.SOURCE),
        (fixed.invariant.task.PATH, fixed.invariant.SOURCE),
        (fixed.invariant.PATH, fixed.SOURCE),
    ):
        doc = b.fresh.read(file)
        assert digest(doc) == expected
        early.expand(mixed, doc.get("outputs", doc)["mixed"])
    target, state = prior.targets()
    for name, vs, truth in (("pairs", p, y), ("mixed", mixed, target)):
        assert {k: float(((v - truth) ** 2).mean()) for k, v in vs.items()} == ref[
            name
        ]["brier"]
    return {"pairs": (p, y, phase), "mixed": (mixed, target, state)}


def evaluate(inputs, added, key, baseline):
    result = {}
    diagnostics = {}
    for name, (p, y, phase) in inputs.items():
        paired = name == "pairs"
        assert not p.keys() & added[name].keys()
        preds = p | added[name]
        assert all(
            v.shape == y.shape and v.min() >= 0 and v.max() <= 1 for v in preds.values()
        )
        contrast = (preds[baseline] - y) ** 2 - (preds[key] - y) ** 2
        diagnostics[name] = early.early(contrast, phase, paired)
        if paired:
            _, seen = pairs.cal.reuse.paired.gap.visibility(phase)
            for v in added[name].values():
                np.testing.assert_allclose(
                    v[..., 0, :][~seen], v[..., 1, :][~seen], rtol=0, atol=1e-12
                )
            result[name] = pairs.cal.score.evaluate(preds, {}, y, phase, key)
        else:
            result[name] = prior.outcome(preds, y, phase, key)
    diagnostics["pass"] = all(v["pass"] for v in diagnostics.values())
    return {
        **result,
        "diagnostic": diagnostics,
        "pass": all(v["pass"] for v in result.values()),
    }


def frozen():
    doc = b.fresh.read(forecast.PATH)
    assert digest(doc) == SOURCE and doc["modes"] == list(forecast.age.MODES)
    assert max(doc["errors"].values()) < 1e-10
    return {name: np.array(doc[name]) for name in ("pairs", "mixed")}


def forecasts(states):
    return {
        name: {
            "age_" + k: row[..., 1].sum(-1).clip(0, 1)
            for k, row in zip(forecast.age.MODES, np.moveaxis(x, -4, 0), strict=True)
        }
        for name, x in states.items()
    }


def report():
    states = frozen()
    added = forecasts(states)
    inputs = controls()
    metrics = {}
    for name, (p, y, phase) in inputs.items():
        np.testing.assert_allclose(
            added[name]["age_legacy"], p["apply"], rtol=0, atol=1e-10
        )
        truth = np.where(phase >= 3, 3, phase)
        one_hot = np.eye(4)[truth]
        metrics[name] = {}
        for k, z in zip(
            forecast.age.MODES, np.moveaxis(states[name], -4, 0), strict=True
        ):
            prob = z.sum(-1)
            metrics[name][k] = {
                "stateLoss": float(((prob - one_hot) ** 2).sum(-1).mean()),
                "returnLoss": float(((prob[..., 3] - (phase >= 3)) ** 2).mean()),
            }
    return {
        "run": 1036,
        "heldTargets": 12288,
        "newTargets": 0,
        "forecasts": SOURCE,
        "state": metrics,
        **evaluate(inputs, added, "age_both", "age_legacy"),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
