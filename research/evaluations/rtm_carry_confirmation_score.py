"""R1628. Compare the value of recheck direction against schedule and current-only."""

import numpy as np
import rtm_carry_confirmation as trial
import torch

LOCK = "f7a8f71048d45f130028d4665347c571925452904a38817ab9786f1318f262e5"
SCORE = "7599535e9927eea74345d7ec73a7de237c1c0ac69e406a87f906085cfd53b1a8"
b, prior = trial.b, trial.previous.prior


def load():
    assert b.decoder.sha256_file(trial.PATH) == LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert (
            tuple(f["names"]) == trial.MODES
            and tuple(f["readers"]) == trial.trial.READERS
        )
        assert str(f["source"]) == trial.previous.LOCK and np.all(
            f["checked"].sum(-1) == 8
        )
        assert not f["evidence"][~f["checked"]].any()
        return {
            m: dict(zip(trial.MODES, v, strict=True))
            for m, v in zip(trial.trial.READERS, f["predictions"], strict=True)
        }


def report():
    prev = prior.reference("1626-rule", SCORE)
    old = trial.previous.load()
    preds = load()
    _, x, t, y, phase, novel = prior.direct.load()
    _, base = trial.study.timed.inputs()
    weights = prior.paired.draws()
    groups = prior.subsets(phase, t)
    models = {}
    improvement = {
        m: (old[m]["current"] - y) ** 2 - (p["support"] - y) ** 2
        for m, p in preds.items()
    }
    for m in trial.study.split.MODELS:
        z = preds[m]
        extra = prior.controls(prev[m], "r1626", 411)
        refs = {"removed": base, "current": old[m]["current"], "live": old[m]["live"]}
        for name in (m, "linear", "bilinear"):
            for key, v in preds[name].items():
                if name == m and key == "support":
                    continue
                label = "confirmation_" + name + "_" + key
                assert label not in extra
                extra[label] = ((v - y) ** 2).mean((1, 2))
                if name == m:
                    refs[key] = v
                elif key == "support":
                    refs[name] = v
        assert len(extra) == 426
        for name, key in (("current", "rule_" + m + "_current"), ("live", "r1626")):
            np.testing.assert_allclose(
                extra[key], ((refs[name] - y) ** 2).mean((1, 2)), rtol=0, atol=1e-12
            )
        row = prior.evaluate(z["support"], extra, base, x, t, y, phase, novel)
        by = prior.stats(z["support"], refs, y, groups, weights)
        paired = {
            name: {
                g: prior.paired.estimate(
                    improvement[m] - improvement[name], weights, mask
                )
                for g, mask in groups.items()
            }
            for name in ("linear", "bilinear")
        }
        tests = {
            "direction": by["scheduled"]["all"]["mean"] > 0,
            "change": by["live"]["changeMatched"]["mean"] > 0,
        }
        models[m] = row | {"paired": by, "interaction": paired, "predictions": tests}
    return {
        "run": 1628,
        "forecasts": LOCK,
        "controls": SCORE,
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
