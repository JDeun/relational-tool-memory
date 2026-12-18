"""R1937. Measure the learned shared threshold and the separate hindsight envelope."""

import json
import sys

import numpy as np
import rtm_carry_delivery_stopping_policy_score as prev
import rtm_carry_delivery_threshold as method
import torch

data = method.data
study = data.study
trial = study.trial
NAMES = ("threshold",) + prev.NAMES
LOCK = "c13c18d2e727b6294ecc01f700ff52c2f7685ea2e3bfc06c2d6d765fece8676a"


def compare(values, groups, old):
    weights = trial.prior.prev.paired.draws()
    rows = {}
    for case, risk in zip(trial.CASES, values, strict=True):
        effects = {}
        for k, loss in zip(NAMES[1:], risk[1:], strict=True):
            d = (loss - risk[0]).reshape(3, 128, 64)
            effects[k] = {
                key: trial.prior.prev.paired.estimate(d, weights, groups[key])
                for key in ("all", *trial.PROTECT)
                if case == "mixture" or key == "all"
            }
            effects[k]["panels"] = d.mean((1, 2)).tolist()
        rows[case] = {
            "effects": effects,
            "brier": dict(zip(NAMES, risk.mean((1, 2)).tolist(), strict=True)),
        }
        for k, v in old[case]["brier"].items():
            assert abs(rows[case]["brier"][k] - v) < 1e-12
    return rows


def bound(features, reward, prob):
    reports = {}
    for k, sl in (
        ("all", slice(0, 384)),
        ("first", slice(0, 128)),
        ("second", slice(128, 256)),
        ("third", slice(256, 384)),
    ):
        a, g, q = features[sl], reward[sl], prob[sl]
        result = method.optimal(a, g, q)
        ref = method.value(a, g, q, 0.01)
        result["overAdaptive"] = (result["totalGain"] - ref) / (64 * len(a))
        assert result["overAdaptive"] >= -1e-12
        reports[k] = result
    return reports


def report(lock, score):
    assert data.sha(method.PATH) == LOCK
    ref = method.PATH.with_name("rtm-autoresearch-1935-stopping-policy.json")
    assert data.sha(ref) == score
    old = json.loads(ref.read_text())
    assert old["source"] == lock
    result = method.prepare()
    with np.load(method.PATH, allow_pickle=False) as f:
        for key, v in result.items():
            np.testing.assert_array_equal(v, f[key])
    doc, base, p, choice = prev.load(lock)
    test = method.policy.batch()[-1].numpy()
    a = method.features(test)
    _, _, matched, y, phase, novel = trial.prior.prev.source.direct.load()
    groups = trial.masks(base, matched, phase, novel)
    q = trial.scenarios()
    values = np.empty((len(q), len(NAMES), 384, 64))
    rewards, prob = [], []
    for j, (rank, slot) in enumerate(doc["decisions"]):
        r, s = prev.combine(rank, slot, choice[:, j])
        t = result["choice"][j]
        w = slot[4 + t, data.run.IDS]
        pred = study.forecast(base, p, j, np.vstack((t, r)), np.vstack((w, s)))
        target = y.reshape(-1, 64)[j]
        loss = (pred - target) ** 2
        values[:, :, j] = np.einsum("ci,ait->cat", q, loss, optimize=True)
        gains, flips = data.bound.suffix(base, p, j, target)
        rewards.append(
            np.stack([g[k, data.run.IDS] for k, g in zip(slot[4:], gains, strict=True)])
        )
        prob.append(q[-1, flips])
    gain = np.stack(rewards)
    weight = np.stack(prob)
    rows = compare(values, groups, old["rows"])
    main = rows["mixture"]["effects"]
    t = float(result["threshold"])
    benefit = method.value(a, gain, weight, t) / y.size
    assert abs(benefit - main["mixture"]["all"]["mean"]) < 1e-12
    oracle = bound(a, gain, weight)
    gates = {
        "margin": min(min(v["panels"]) for v in main.values()) >= 0.0005,
        "paired": all(v["all"]["bounds"][0] > 0 for v in main.values()),
        "protected": all(main["mixture"][k]["mean"] >= 0 for k in trial.PROTECT),
        "original": rows["original"]["effects"]["mixture"]["all"]["mean"] >= -0.0005,
    }
    return {
        "run": 1937,
        "development": True,
        "source": LOCK,
        "reference": score,
        "newTargets": 0,
        "primary": "threshold",
        "threshold": t,
        "rows": rows,
        "gates": gates,
        "pass": all(gates.values()),
        "hindsight": oracle,
        "predictionMet": max(x["overAdaptive"] for x in oracle.values()) < 0.0005
        and abs(main["internal"]["all"]["mean"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, allow_nan=False, indent=2))
