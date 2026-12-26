"""R1098. Compare six same-cost online policies on four possible signed actions."""

import numpy as np
import rtm_age_fault_actions as study
import torch

old = study.policy.old
LOCK = "75eaae801fc3483dfce8f60c5864bc9422a79845d32420944e7beafea0a23be6"


def compare(losses, name, k, choices):
    loss = losses[name]
    vs = {}
    for n, x in losses.items():
        if n == name or n == "upper":
            continue
        r = study.trial.audited.inference.compare(x - loss, k == "pairs")
        r["pass"] = bool(
            r["gain"] >= 0.0005 and r["bounds"][0] > 0 and min(r["families"]) >= 0
        )
        vs[n] = r
    best = min(float(v.mean()) for n, v in losses.items() if n != "upper")
    return {
        "vs": vs,
        "pass": all(r["pass"] for r in vs.values()),
        "brier": {n: float(p.mean()) for n, p in losses.items()},
        "choices": {
            n: np.bincount(a, minlength=4).tolist() for n, a in choices.items()
        },
        "samePosition": int((choices["sensitive"] == choices["immediate"]).sum()),
        "oracleVsBest": best - float(losses["upper"].mean()),
        "oracleVsImmediate": float((losses["immediate"] - losses["upper"]).mean()),
    }


def report():
    doc = study.b.fresh.read(study.PATH)
    policy = study.b.fresh.read(study.policy.PATH)
    assert study.digest(doc) == LOCK and doc["source"] == study.LOCK == study.digest(
        policy
    )
    ref, _, _, plans, _ = old.load()
    choices = {
        n: np.array([r[n] for r in policy["entries"]])
        for n in ("sensitive", "uncertain")
    }
    choices.update(
        {
            "first": np.zeros(192, int),
            "last": np.full(192, 3),
            "immediate": plans["immediate"][0].argmax(1),
        }
    )
    forecasts = np.asarray(doc["outputs"])
    assert forecasts.shape == (192, 4, 64)
    results = {}
    for k, (_, y, _) in study.trial.study.full.score.controls().items():
        sl = slice(128) if k == "pairs" else slice(128, None)
        outcomes = np.stack(
            [(old.base.shape(forecasts[:, i], k) - y) ** 2 for i in range(4)], axis=-2
        )
        losses = {
            name: (old.base.shape(forecasts[np.arange(192), index], k) - y) ** 2
            for name, index in choices.items()
        }
        losses["none"] = (old.base.shape(ref, k) - y) ** 2
        losses["uniform"] = outcomes.mean(-2)
        select = outcomes.mean(-1).argmin(-1)
        losses["upper"] = np.take_along_axis(
            outcomes, select[..., None, None], axis=-2
        ).squeeze(-2)
        np.testing.assert_allclose(
            losses["upper"].mean(-1), outcomes.mean(-1).min(-1), rtol=0, atol=1e-12
        )
        results[k] = compare(
            losses, "sensitive", k, {n: v[sl] for n, v in choices.items()}
        )
    return {
        "run": 1098,
        "forecasts": LOCK,
        "heldTargets": 12288,
        "newTargets": 0,
        "panels": results,
        "pass": all(x["pass"] for x in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    study.b.decoder.print_report(report())
