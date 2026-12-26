"""R1626. Measure expiry effects separately from the choice of internal reader."""

import numpy as np
import rtm_carry_attenuation as bounds
import rtm_carry_rule as trial
import torch

LOCK = "078d723c57b87ad031ca9e31f1a9568b23a0872c879a8bf2b1ec2cf23bfa051a"
b, prior = trial.b, trial.prior


def load():
    assert b.decoder.sha256_file(trial.PATH) == LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == trial.MODES and tuple(f["readers"]) == trial.READERS
        assert (
            str(f["source"]) == trial.study.prior.LOCK
            and str(f["direct"]) == trial.study.timing.LOCKS[1113]
        )
        assert (f["revoked"] > 0).all()
        return {
            m: dict(zip(trial.MODES, v, strict=True))
            for m, v in zip(trial.READERS, f["predictions"], strict=True)
        }


def effects(z, y):
    return {k: (z[k] - y) ** 2 - (z["live"] - y) ** 2 for k in ("current", "retain")}


def report():
    prev = prior.reference("1623-fault", bounds.SCORE)
    preds = load()
    _, x, t, y, phase, novel = prior.direct.load()
    _, base = trial.study.timed.inputs()
    weights = prior.paired.draws()
    groups = prior.subsets(phase, t)
    groups["returnedMatched"] = (phase >= 3) & t[..., None]
    models = {}
    for m in trial.study.split.MODELS:
        z = preds[m]
        extra = prior.controls(prev[m], "r1623", 396)
        refs = {"removed": base}
        for name in (m, "linear", "bilinear"):
            for key, v in preds[name].items():
                if name == m and key == "live":
                    continue
                label = "rule_" + name + "_" + key
                assert label not in extra
                extra[label] = ((v - y) ** 2).mean((1, 2))
                if name == m:
                    refs[key] = v
                elif key == "live":
                    refs[name] = v
        assert len(extra) == 411
        row = prior.evaluate(z["live"], extra, base, x, t, y, phase, novel)
        by = prior.stats(z["live"], refs, y, groups, weights)
        effect = effects(z, y)
        paired = {}
        for name in ("linear", "bilinear"):
            other = effects(preds[name], y)
            paired[name] = {
                k: {
                    g: prior.paired.estimate(effect[k] - other[k], weights, mask)
                    for g, mask in groups.items()
                }
                for k in effect
            }
        tests = {
            "return": by["retain"]["returned"]["mean"] > 0,
            "change": by["current"]["changeMatched"]["mean"] > 0,
        }
        models[m] = row | {"paired": by, "interaction": paired, "predictions": tests}
    return {
        "run": 1626,
        "forecasts": LOCK,
        "controls": bounds.SCORE,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": models,
        "predictionMet": all(
            all(models[m]["predictions"].values()) for m in ("olmo-1b", "qwen-2b")
        ),
        "pass": all(r["pass"] for r in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
