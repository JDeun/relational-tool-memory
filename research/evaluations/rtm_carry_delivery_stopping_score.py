"""R1931. Compare all stopping rules on the same full prediction horizon."""

import json
import sys

import numpy as np
import rtm_carry_delivery_stopping as study
import torch

trial = study.trial
names = study.NAMES


def report(lock):
    assert study.tree.sha(study.PATH) == lock
    doc, base, p = study.verify()
    _, _, matched, y, phase, novel = trial.prior.prev.source.direct.load()
    groups = trial.masks(base, matched, phase, novel)
    w = trial.prior.prev.paired.draws()
    q = trial.scenarios()
    values = np.empty((len(q), len(names), 384, 64))
    timing = np.zeros((len(q), len(names) - 2, 8))
    for j, (rank, slot) in enumerate(doc["decisions"]):
        pred = study.forecast(base, p, j, rank, slot)
        losses = (pred - y.reshape(-1, 64)[j]) ** 2
        values[:, :, j] = np.einsum("ci,ait->cat", q, losses, optimize=True)
        hist = rank[:, study.run.IDS ^ base["original"][j]]
        timing += np.einsum("ci,aik->cak", q, np.eye(8)[hist], optimize=True) / 384
    np.testing.assert_allclose(
        values[-1], 0.5 * values[0] + 0.25 * (values[4] + values[5]), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(timing.sum(-1), 1, atol=1e-12, rtol=0)
    rows = {}
    for name, risk, h in zip(trial.CASES, values, timing, strict=True):
        effects = {}
        for key, loss in zip(names[1:], risk[1:], strict=True):
            d = (loss - risk[0]).reshape(3, 128, 64)
            effects[key] = {
                k: trial.prior.prev.paired.estimate(d, w, groups[k])
                for k in ("all", *trial.PROTECT)
                if name == "mixture" or k == "all"
            }
            effects[key]["panels"] = d.mean((1, 2)).tolist()
        rows[name] = {
            "effects": effects,
            "brier": dict(zip(names, risk.mean((1, 2)).tolist(), strict=True)),
            "timing": dict(zip(names[:-2], h.tolist(), strict=True)),
        }
    main = rows["mixture"]["effects"]
    gates = {
        "margin": min(min(v["panels"]) for v in main.values()) >= 0.0005,
        "paired": all(v["all"]["bounds"][0] > 0 for v in main.values()),
        "protected": all(main["mixture"][k]["mean"] >= 0 for k in trial.PROTECT),
        "original": rows["original"]["effects"]["mixture"]["all"]["mean"] >= -0.0005,
    }
    return {
        "run": 1931,
        "source": lock,
        "development": True,
        "events": int(y.size),
        "newTargets": 0,
        "rows": rows,
        "predictionMet": main["fixed4"]["all"]["mean"] > 0
        and min(min(main[k]["panels"]) for k in names[4:12]) < 0.0005,
        "gates": gates,
        "pass": all(gates.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False, indent=2))
