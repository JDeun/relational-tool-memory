"""R1908. Assess one recheck on current and subsequent predictions without lookahead."""

import json
import sys

import numpy as np
import rtm_carry_delivery_review as study
import torch

trial = study.prev
run = study.run
NAMES = study.RULES + ("random", "mixture", "interval")


def load(lock):
    assert study.tree.sha(study.PATH) == lock
    base = trial.load(study.LOCK)
    with np.load(study.PATH, allow_pickle=False) as raw:
        assert str(raw["source"]) == study.LOCK and tuple(raw["rules"]) == study.RULES
        doc = {k: raw[k] for k in raw.files}
    p = doc["predictions"]
    assert (
        p.shape == (4, 2, base["predictions"].shape[1]) and 0 <= p.min() <= p.max() <= 1
    )
    decisions, impact = study.decide(doc["posterior"], p[:, :, doc["location"]])
    np.testing.assert_array_equal(decisions, doc["choice"])
    np.testing.assert_array_equal(impact, doc["impact"])
    return doc, base


def actions(doc, base, j):
    steps = base["steps"][j]
    original = base["original"][j]
    idx = run.indices(steps, base["offsets"][j], original)
    # The policy only sees the first four received bits. Flip flags are used
    # by the simulator to return the result of the chosen signed lookup.
    prefix = (original ^ run.IDS) % 16
    np.testing.assert_array_equal(idx[:, steps[3]], doc["location"][j, prefix])
    choice = doc["choice"][:, j, prefix]
    p = doc["predictions"]
    flag = run.MASKS[run.IDS[None, :], choice]
    out = p[choice[..., None], flag[..., None], idx[None]]
    prior = base["predictions"][[7, 5]][:, idx]
    before = steps[3]
    np.testing.assert_array_equal(
        out[:, :, :before],
        np.broadcast_to(prior[0, :, :before], out[:, :, :before].shape),
    )
    return out, prior, choice, flag


def risks(doc, base, y):
    actions_n = len(doc["choice"])
    q = trial.scenarios()
    values = np.empty((len(q), actions_n + 3, 384, 64))
    rates = np.zeros((len(q), actions_n))
    for j, outcome in enumerate(y.reshape(-1, 64)):
        out, prior, _, flag = actions(doc, base, j)
        loss = (out - outcome) ** 2
        # Uniform choice among four lookups, not an average of forecasts.
        data = np.concatenate(
            [loss, loss[3:7].mean(0, keepdims=True), (prior - outcome) ** 2]
        )
        values[:, :, j] = np.einsum("ci,ait->cat", q, data, optimize=True)
        rates += q @ flag.T / 384
    np.testing.assert_allclose(
        values[-1], 0.5 * values[0] + 0.25 * (values[4] + values[5]), atol=1e-12, rtol=0
    )
    return values.reshape(len(q), actions_n + 3, 3, 128, 64), rates


def report(lock):
    doc, base = load(lock)
    rows, gates = grade(doc, base)
    main = rows["mixture"]["effects"]
    predicted = (
        main["likely"]["current"]["mean"] > 0 and min(main["latest"]["panels"]) < 0.0005
    )
    return {
        "run": 1908,
        "source": lock,
        "newTargets": 0,
        "development": True,
        "rows": rows,
        "predictionMet": predicted,
        "gates": gates,
        "pass": all(gates.values()),
    }


def grade(doc, base, extra=()):
    rules = study.RULES + extra
    names = rules + NAMES[-3:]
    assert len(doc["choice"]) == len(rules) and len(set(names)) == len(names)
    index = len(study.RULES) if extra else 0
    _, _, matched, y, phase, novel = trial.prior.prev.source.direct.load()
    groups = trial.masks(base, matched, phase, novel)
    t = base["steps"][:, 3].reshape(3, 128, 1)
    groups.update(
        {
            "current": np.arange(64) == t,
            "future": np.arange(64) > t,
            "reviewed": np.arange(64) >= t,
        }
    )
    for k in trial.PROTECT:
        groups["reviewed_" + k] = groups[k] & groups["reviewed"]
    draws = trial.prior.prev.paired.draws()
    values, rates = risks(doc, base, y)
    rows = {}
    for case, risk, rate in zip(trial.CASES, values, rates, strict=True):
        effects = {}
        for i, (k, v) in enumerate(zip(names, risk, strict=True)):
            if i == index:
                continue
            d = v - risk[index]
            effects[k] = {
                s: trial.prior.prev.paired.estimate(d, draws, m)
                for s, m in groups.items()
                if case in ("burst", "mixture")
                or s in ("all", "reviewed", "current", "future")
            }
            m = groups["reviewed"]
            effects[k]["panels"] = ((d * m).sum((1, 2)) / m.sum((1, 2))).tolist()
        rows[case] = {
            "effects": effects,
            "correctedFraction": dict(zip(rules, rate.tolist(), strict=True)),
            "reviewedBrier": dict(
                zip(names, risk[:, groups["reviewed"]].mean(1).tolist(), strict=True)
            ),
        }
    main = rows["mixture"]["effects"]
    gates = {
        "panels": min(min(v["panels"]) for v in main.values()) >= 0.0005,
        "paired": all(v["reviewed"]["bounds"][0] > 0 for v in main.values()),
        "protected": all(
            main["mixture"]["reviewed_" + k]["mean"] >= 0 for k in trial.PROTECT
        ),
        "original": rows["original"]["effects"]["mixture"]["reviewed"]["mean"]
        >= -0.0005,
    }
    return rows, gates


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
