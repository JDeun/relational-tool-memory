"""R2086. Score R2085 without treating alternative deliveries as new outcomes."""

import json
import sys

import numpy as np
import rtm_carry_delivery_mixture_score as score
import rtm_carry_online_recovery as model
import torch


def report(lock):
    assert model.tree.sha(model.PATH) == lock
    with np.load(model.PATH) as f:
        doc = {k: f[k] for k in f.files}
    model.verify(doc)
    _, _, matched, y, phase, novel = score.prior.prev.source.direct.load()
    masks = score.masks(doc, matched, phase, novel)
    masks["recovered"] = masks["returnedRule"] | masks["returnedFault"]
    assert not (masks["returnedRule"] & masks["returnedFault"]).any()
    w = model.data.WEIGHT
    np.testing.assert_array_equal(w, [0.5] + [1 / 16] * 8)
    loss = (doc["forecast"] - y.reshape(1, 384, 1, 64)) ** 2
    risk = np.einsum("ahpt,p->aht", loss, w).reshape(4, 3, 128, 64)
    draws = score.prior.prev.paired.draws()
    results = {}
    for j, control in enumerate(model.NAMES[1:], 1):
        d = risk[j] - risk[0]
        effects = {
            k: score.prior.prev.paired.estimate(d, draws, masks[k])
            for k in ("all", "recovered", *score.PROTECT)
        }
        effects["panels"] = d.mean((1, 2)).tolist()
        assert abs(np.mean(effects["panels"]) - effects["all"]["mean"]) < 1e-12
        results[control] = effects
    main = results["reset"]["recovered"]
    tests = {
        "margin": main["mean"] >= 0.0005,
        "positive": main["bounds"][0] > 0,
        "overall": results["exact"]["all"]["mean"] >= -0.0005,
    }
    return {
        "run": 2086,
        "source": lock,
        "histories": 384,
        "requests": 24576,
        "draws": len(draws),
        "brier": dict(zip(model.NAMES, risk.mean((1, 2, 3)).tolist(), strict=True)),
        "gain": results,
        "gates": tests,
        "pass": all(tests.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
