"""R1852. Spend one check on the historical record or on the received reply."""

import json
import sys

import numpy as np
import rtm_trust_analog_allocate as run
import rtm_trust_analog_likelihood_score as study
import torch

fit, phase = run.fit, study.phase
REF = "f8d8fa373c1a0b5d82059045dba920c29af1f04a0671ad7f64c68e70ecc67823"
PRIMARY = "internal_choose"


def plan(joint):
    # Axes: result of inspecting history, actual reply, ..., binary outcome.
    # The incoming joint is already weighted by the observed delivery.
    def inspect(branch):
        mass = branch.sum(-1)
        mean = branch[..., 1] / mass
        weight = mass / mass.sum(0)
        return mean, weight[0] * weight[1] * (mean[0] - mean[1]) ** 2

    h, vh = inspect(joint.sum(1))
    r, vr = inspect(joint.sum(0))
    marginal = joint.sum((0, 1))
    before = marginal[..., 1] / marginal.sum(-1)
    return h, r, before, vh, vr


def policy(mass, prob, hit, e):
    raw = mass.sum(-2).swapaxes(1, 2)
    joint = raw * np.stack([1 - prob, prob])[:, None, ..., None]
    out = {k: [] for k in ("choose", "history", "current", "none", "usesCurrent")}
    for a in (1 - e, e):
        weight = np.array([a, 1 - a]).reshape(1, 2, 1, 1, 1)
        h, r, before, vh, vr = plan(joint * weight)
        # Tie break toward the current delivery. Ignore only roundoff at exact ties.
        current = vr >= vh - 1e-15
        history = np.where(hit, h[1], h[0])
        out["current"].append(r[0])
        out["history"].append(history)
        out["none"].append(before)
        out["choose"].append(np.where(current, r[0], history))
        out["usesCurrent"].append(current)
    return {k: np.stack(v, axis=0) for k, v in out.items()}


def risks(ctx, scores, prob, hit, y, e):
    def avg(a):
        return (1 - e) * a[0] + e * a[1]

    values = {}
    choices = {}
    for name, s in zip(
        (*fit.tilt.ARMS, "q"), (*scores, np.zeros_like(scores[0])), strict=True
    ):
        mass = fit.calibrated(ctx, torch.from_numpy(s)).numpy()
        predictions = policy(mass, prob, hit, e)
        choices[name] = avg(predictions.pop("usesCurrent"))
        for k, p in predictions.items():
            assert p.min() >= 0 and p.max() <= 1
            values[name + "_" + k] = avg((p - y.ravel()) ** 2)
        if name == "q":
            assert np.all(choices[name] == 1)
            np.testing.assert_allclose(
                predictions["choose"], predictions["current"], atol=1e-12, rtol=0
            )
            original = ctx[0, 0].numpy().sum(-2)
            raw = original[:, 1] / original.sum(-1)
            np.testing.assert_allclose(
                predictions["current"],
                np.broadcast_to(raw, predictions["current"].shape),
                rtol=0,
                atol=1e-12,
            )
            del values["q_choose"], values["q_history"]
    return values, choices


def summary(data, y, stage, sel, pi, draws):
    values, choices = data

    def mix(x):
        return (pi * x[0] + (1 - pi) * x[1:].mean(0)).reshape(y.shape)

    costs = {k: mix(x) for k, x in values.items()}
    a = costs[PRIMARY]
    details = {}
    for k, v in costs.items():
        pair = phase.grade.source.grade.compare((v - a)[sel].mean(1), draws)
        by = {}
        for t in range(5):
            mask = (stage == t) & sel[:, None]
            by[str(t)] = {
                "n": int(mask.sum()),
                "tool": float(v[mask].mean()) if mask.any() else None,
            }
        details[k] = pair | {"brier": float(v[sel].mean()), "byStage": by}
    return details, {k: float(mix(x)[sel].mean()) for k, x in choices.items()}


def verify(f, old, key, rows, ytrain, bank):
    s = f[key]
    assert s.shape == (6, 2, 8, 1792, 4) and np.isfinite(s).all()
    views, p, pick, hit = run.inputs(
        rows[key], rows["train"], ytrain, bank[key + "Index"], bank[key + "Distance"]
    )
    np.testing.assert_array_equal(p, f[key + "Prob"])
    np.testing.assert_array_equal(pick, f[key + "Pick"])
    np.testing.assert_array_equal(
        np.where(hit[..., None], s[:, 1], s[:, 0]), old[key][:, 1]
    )
    assert f[key + "Checks"].max() < 1e-8
    for arm in ("direct", "nonlinear"):
        for i, x in enumerate(views):
            w = torch.from_numpy(old[arm + "W"])
            actual = fit.tilt.score(None, x.flatten(0, 1), w, arm)
            np.testing.assert_allclose(
                actual.numpy().reshape(8, -1, 4),
                s[fit.tilt.ARMS.index(arm), i],
                atol=1e-10,
                rtol=0,
            )
    return s, p, hit


def report(lock):
    sha = fit.mem.data.seal.sha
    path = fit.mem.data.root / "rtm-autoresearch-1850-likelihood.json"
    assert sha(path) == REF and sha(fit.PATH) == run.LOCK and sha(run.PATH) == lock
    assert sha(fit.mem.PATH) == run.learn.exp.LOCK
    ref = json.loads(path.read_text())["panels"]
    rows, ytrain = fit.mem.inputs()
    draws = phase.grade.source.grade.score.draws()
    panels = {k: {} for k in ref}
    with (
        np.load(run.PATH, allow_pickle=False) as f,
        np.load(fit.PATH, allow_pickle=False) as old,
        np.load(fit.mem.PATH, allow_pickle=False) as bank,
    ):
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        assert str(f["source"]) == run.LOCK and tuple(f["names"]) == fit.tilt.ARMS
        for key, y, valid, stage in phase.phases():
            s, p, hit = verify(f, old, key, rows, ytrain, bank)
            ctx = fit.context(rows[key])
            for e in phase.grade.RATES:
                data = risks(ctx, s, p, hit, y, e)
                for tag, pi in (("mixture", 0.5), ("clean", 1.0), ("corrupted", 0.0)):
                    for i, period in enumerate(("usual", "shifted")):
                        name = key + "_" + period
                        row = panels[tag].setdefault(name, {}).setdefault(str(e), {})
                        row["currentRate"] = {}
                        for label, m in (("matched", valid), ("mismatch", ~valid)):
                            sel = (np.arange(256) // 128 == i) & m
                            assert sel.sum() == 64
                            v, choice = summary(data, y, stage, sel, pi, draws)
                            row[label] = v
                            row["currentRate"][label] = choice
                            prev = ref[tag][name][str(e)][label]
                            for arm in fit.tilt.ARMS:
                                assert (
                                    abs(
                                        v[arm + "_history"]["brier"]
                                        - prev["likelihood_" + arm + "_after"]["brier"]
                                    )
                                    < 1e-12
                                )
                            assert (
                                abs(v["q_none"]["brier"] - prev["weight"]["brier"])
                                < 1e-12
                            )
                        a, b = (
                            row["matched"][k]["byStage"] for k in (PRIMARY, "q_current")
                        )
                        row["protected"] = all(
                            a[t]["n"] > 0 and a[t]["tool"] <= b[t]["tool"]
                            for t in ("1", "2")
                        )
                        row["passes"] = (
                            row["protected"]
                            and row["mismatch"]["q_current"]["gain"] >= 0
                            and all(
                                v["better"]
                                for k, v in row["matched"].items()
                                if k != PRIMARY
                            )
                        )
    return {
        "run": 1852,
        "source": lock,
        "reference": REF,
        "development": True,
        "primary": PRIMARY,
        "panels": panels,
        "passes": all(
            r["passes"] for v in panels["mixture"].values() for r in v.values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
