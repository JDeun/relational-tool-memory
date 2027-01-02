"""R1492. Retrospective full-history decision ceilings on R1381 only."""

import json

import numpy as np
import rtm_trust_receipt_scope_score as prior
import torch

train, grade, b, trial = prior.train, prior.grade, prior.b, prior.trial
REF = trial.root / "rtm-autoresearch-1491-scope.json"


def options(cost, acts):
    n, h, k = cost.shape
    assert k == 2 and np.isfinite(cost).all() and cost.min() >= 0 and cost.max() <= 1
    grid = np.arange(n)

    def fixed(name):
        t, side = acts[name].T
        assert t.min() >= 0 and t.max() < h and side.min() >= 0 and side.max() < k
        return t * k + side

    main, off, raw = map(fixed, ("scope", "off", "scope_off"))
    assert main.max() < 2 and raw.max() < 2
    t = np.arange(h) * k
    flat = cost.reshape(n, -1)

    def best(c):
        return c[grid, flat[grid[:, None], c].argmin(1)]

    ids = {
        "scopeOrDisabled": best(np.stack([main, raw], 1)),
        "scopeOrWait": best(np.stack([main, off], 1)),
        "immediate": flat[:, :k].argmin(1),
        "eitherOrWait": best(np.stack([off, np.zeros(n, int), np.ones(n, int)], 1)),
        "timingOnly": best(t[None, :] + (off % 2)[:, None]),
        "bothFree": flat.argmin(1),
    }
    for a, c in (
        ("bothFree", "timingOnly"),
        ("bothFree", "eitherOrWait"),
        ("eitherOrWait", "immediate"),
        ("eitherOrWait", "scopeOrWait"),
        ("immediate", "scopeOrDisabled"),
    ):
        assert (flat[grid, ids[a]] <= flat[grid, ids[c]]).all()
    return ids


def assess(choices, cost, ys, base, conditional, flags, phase, losses, counts):
    out = {}
    controls = {k: v for k, v in losses.items() if k not in ("none", "both")}
    for name, idx in choices.items():
        acts = np.stack([idx // 2, idx % 2], 1)
        forks = prior.scope.plan.paths(base, conditional, acts)
        bit = flags[np.arange(len(idx)), idx % 2]
        pred = np.where(bit[:, None], forks[..., 1], forks[..., 0])
        err = (pred - ys) ** 2
        np.testing.assert_allclose(
            err.mean(1),
            cost.reshape(len(idx), -1)[np.arange(len(idx)), idx],
            atol=1e-12,
            rtol=0,
        )
        gains = {
            k: trial.grade.compare((v - err).reshape(8, 16, 64), counts)
            for k, v in controls.items()
        }
        worst = min(gains, key=lambda k: gains[k]["gain"])
        linked = flags[:, 0]
        masks = {
            "matched": linked,
            "wrong": ~linked,
            "ruleReturn": phase == 3,
            "channelReturn": phase == 4,
        }
        guard = {
            k: {m: float((controls[k] - err)[a].mean()) for m, a in masks.items()}
            for k in ("off", "scope_off", "always_a")
        }
        good = (
            min(x for k in ("off", "scope_off") for x in guard[k].values()) >= 0
            and min(guard["always_a"][k] for k in ("matched", "wrong")) >= -0.0005
        )
        out[name] = {
            "mean": float(err.mean()),
            "gains": gains,
            "worst": worst,
            "margin": gains[worst]["gain"],
            "allMeansPossible": gains[worst]["gain"] >= 0.0005,
            "allFamiliesPositive": all(
                min(row["families"]) > 0 for row in gains.values()
            ),
            "protection": guard,
            "bestActionGuard": good,
            "atZero": int((idx < 2).sum()),
            "b": int((idx % 2).sum()),
        }
    return out


def run():
    ref = json.loads(REF.read_bytes())
    d = b.fresh.read(train.PATH)
    assert ref["inputs"] == train.digest(d)
    original = json.loads(train.h.limit.REF.read_bytes())
    _, arms, flags, acts = grade.inputs(original["publication"])
    _, _, y, phase, links = grade.previous.load()
    np.testing.assert_array_equal(flags[:, 0], links.ravel())
    y, phase = y.reshape(-1, 64), phase.reshape(-1, 64)
    prior_doc = b.fresh.read(prior.scope.plan.PATH)
    base, sides = map(np.array, (prior_doc["direct"], prior_doc["conditional"]))
    table = train.h.limit.table(y, base, sides, flags)
    for k, a in d["actions"].items():
        m = acts[k] = np.array(a)
        forks = prior.scope.plan.paths(base, sides, m)
        bit = flags[np.arange(256), m[:, 1]]
        arms[k] = np.where(bit[:, None], forks[..., 1], forks[..., 0])
    choices = options(table, acts)
    losses = {k: (v - y) ** 2 for k, v in arms.items()}
    losses["coin"] = (losses["always_a"] + losses["always_b"]) / 2
    counts = trial.grade.draws()
    out = {}
    for n, i in (("usual", 0), ("shifted", 128)):
        r = slice(i, i + 128)
        current = {k: v[r] for k, v in losses.items()}
        assert set(current) == set(ref["panels"][n]["brier"])
        for k, v in current.items():
            assert abs(v.mean() - ref["panels"][n]["brier"][k]) < 1e-12
        out[n] = assess(
            {k: v[r] for k, v in choices.items()},
            table[r],
            y[r],
            base[r],
            sides[r],
            flags[r],
            phase[r],
            current,
            counts,
        )
        assert (
            abs(
                out[n]["bothFree"]["mean"]
                - json.loads(
                    (trial.root / "rtm-autoresearch-1467-limit.json").read_bytes()
                )["panels"][n]["perHistoryOracle"]
            )
            < 1e-12
        )
    return {
        "run": 1492,
        "reference": trial.sha(REF),
        "newTargets": 0,
        "retrospectiveOnly": True,
        "panels": out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(run())
