"""R1992. Separate detection of serial dependence from downstream tool gains."""

import json
import sys

import numpy as np
import rtm_carry_delivery_persistence as policy
import torch

study = policy.study
trial = policy.channel.prev.trial
paired = trial.prior.prev.paired
sha = study.study.tree.sha
NAMES = ("joint", "middle", "hard", "soft")


def ratio(a, b, w):
    num = a.sum(-1).ravel()
    den = b.sum(-1).ravel()
    totals = w @ den
    assert totals.min() > 0
    return {
        "mean": float(num.sum() / den.sum()),
        "expectedCount": float(den.sum()),
        "bounds": np.quantile((w @ num) / totals, [0.025, 0.975]).tolist(),
    }


def report(lock):
    ref = policy.PATH.with_name("rtm-autoresearch-1990-channel-effects.json")
    assert (
        sha(ref) == "e927ce44ed5c15e623a4e071b7fa72b41ba8492f7450b84968fd799c39985f49"
    )
    assert sha(policy.PATH) == lock
    before = json.loads(ref.read_text())
    record, base, p, mid, choices, prob = policy.prepare()
    policy.verify(record)
    _, _, _, y, _, _ = trial.prior.prev.source.direct.load()
    w = paired.draws()
    q = trial.scenarios()
    np.testing.assert_allclose(
        q[[4, 5]], policy.run.priors()[[3, 4]], atol=1e-14, rtol=0
    )
    values = []
    diag = []
    for i, t in enumerate(y.reshape(-1, 64)):
        pred, z, active, no = policy.forecast(base, p, mid, choices, prob, i)
        values.append(np.einsum("ci,ait->cat", q, (pred - t) ** 2, optimize=True))
        rates = []
        for label, weight in enumerate(q[[4, 5]]):
            terms = np.stack(
                [
                    active,
                    active * (0.25 - (z - label) ** 2),
                    active * ((no - label) ** 2 - (z - label) ** 2),
                    active * (z > 0.5),
                ]
            )
            rates.append(np.einsum("i,ait->at", weight, terms, optimize=True))
        diag.append(np.mean(rates, axis=0))
    mass, skill, extra, rate = np.stack(diag, axis=1).reshape(4, 3, 128, 64)
    signal = {
        "vsChance": ratio(skill, mass, w),
        "vsNoLookup": ratio(extra, mass, w),
        "hardRate": ratio(rate, mass, w),
    }
    losses = np.stack(values, axis=2).reshape(8, 4, 3, 128, 64)
    rows = {}
    for name, v in zip(
        (*trial.CASES, "equal"), [*losses, losses[[4, 5]].mean(0)], strict=True
    ):
        if name != "equal":
            old = before["cases"][name]
            assert abs(v[1].mean() - old["middle"]) < 1e-12
            assert abs((v[1] - v[0]).mean() - old["dependence"]["mean"]) < 1e-12
        gains = {
            a: {
                k: paired.estimate(v[j] - v[i], w, np.ones_like(y, bool))
                for j, k in enumerate(NAMES[:2])
            }
            for i, a in enumerate(NAMES[2:], 2)
        }
        rows[name] = {
            "brier": dict(zip(NAMES, v.mean((1, 2, 3)).tolist(), strict=True)),
            "gain": gains,
        }
    won = all(g["bounds"][0] > 0 for g in rows["equal"]["gain"]["hard"].values())
    return {
        "run": 1992,
        "development": True,
        "source": lock,
        "reference": sha(ref),
        "newTargets": 0,
        "signal": signal,
        "cases": rows,
        "predictionMet": signal["vsChance"]["mean"] > 0 and not won,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), allow_nan=False, indent=2, sort_keys=True))
