"""R5327. Attribute shifted losses and certify joint constraints on both histories."""

import json

import numpy as np
import rtm_carry_online_budget_group_trust as group
import rtm_carry_online_budget_observable_pairs as pairs

REG = "804f498377d429086d6c6de25bb2a2f238ac40e0"
LOCK = "0960c03e97b9f8b3b8efb2c2a3a5fc3c109e6f71aedc68ac4ab989d7bdb3ba42"
limit, trial = pairs.limit, pairs.trial
f, Q = trial.f, trial.Q


def effects(x, old, new):
    if (
        old.shape != new.shape
        or old.size not in (288, 576)
        or x.shape[-2:] != (2, old.size)
    ):
        raise ValueError("Expected compatible tables and moments")
    a, b = x[..., 0, :], x[..., 1, :]
    change = (new - old) * (2 * b - a * (new + old))
    direct = (2 * b - a * new) @ new - (2 * b - a * old) @ old
    grouped = change.reshape(*change.shape[:-1], 72, 4, -1).sum((-1, -3))
    np.testing.assert_allclose(grouped.sum(-1), direct, rtol=0, atol=1e-12)
    return grouped


def joint_system(data, doc, ref, run):
    packed = {k: pairs.combine(x, 6) for k, x in data.items()}
    system = trial.build(limit.build(doc, ref, (0, 1), 72, "best"), packed, doc)
    train = np.asarray(run["groups"][0])
    for u, row in enumerate(train):
        a, b = row
        n = Q(run["mass"][u])
        assert n > 0 and a.min() >= 0
        system["train/" + str(u)] = [
            Q(run["constants"][u]) / n,
            *[2 * Q(x) / n for x in b],
            *[-Q(x) / n for x in a],
        ]
    assert len(system) == 120
    return system


def report(path=f.ROOT / "rtm-autoresearch-5325-group-trust.json"):
    assert f.pred.sha(path) == LOCK
    run = json.loads(path.read_text())
    docs = []
    locks = (pairs.LOCK, group.LOCK, limit.LOCK, trial.factor.LOCK)
    for name, lock in zip(
        (
            "5322-observable-limit",
            "5323-split-trust",
            "5315-change-factor",
            "5314-change-trust",
        ),
        locks,
        strict=True,
    ):
        p = f.ROOT / ("rtm-autoresearch-" + name + ".json")
        assert f.pred.sha(p) == lock
        docs.append(json.loads(p.read_text()))
    archive, old, doc, ref = docs
    assert run["windows"] == doc["windows"] == old["windows"]
    assert run["methods"][6] == "average"
    data = {k: np.array(v) for k, v in archive["stats"].items()}
    fit = run["fit"][0]
    new, avg = [np.array(fit[name]) for name in ("rates", "average")]
    split = np.array(old["trust"][0])
    train = np.array(run["groups"][0]) / np.array(run["mass"])[:, None, None]
    past = effects(train, avg, new)
    error = float(
        abs(
            past.sum(-1) - (np.array(fit["protectedTrain"]) - fit["averageTrain"])
        ).max()
    )
    result = {}
    for key, x in data.items():
        c = np.array(doc["results"][key]["stats"])[..., 0]
        a, b = x[..., 0, :], x[..., 1, :]
        for t, target in (
            (split, np.array(old["gains"][key])[..., 0]),
            (np.repeat(new, 2), np.array(run["gains"][key])[..., 0]),
        ):
            expected = c + (2 * b - a * t) @ t
            error = max(error, float(abs(expected - target).max()))
        t = np.repeat(avg, 2)
        mean = c + (2 * b - a * t) @ t
        error = max(
            error,
            float(abs(mean[0] - np.array(run["blocks"][key]).mean(0)[..., 6]).max()),
        )
        result[key] = {
            "split": effects(x, split, np.repeat(new, 2)).tolist(),
            "average": effects(x, t, np.repeat(new, 2)).tolist(),
            "meanGain": mean.tolist(),
        }
    assert error < 1e-12, error
    return {
        "run": 5327,
        "sources": [LOCK, *locks],
        "registration": REG,
        "exploratory": True,
        "hindsight": True,
        "error": error,
        "windows": run["windows"],
        "arms": run["arms"],
        "strata": ["earlyLow", "earlyHigh", "lateLow", "lateHigh"],
        "past": past.tolist(),
        "test": result,
        "joint": limit.decide(joint_system(data, doc, ref, run)),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
