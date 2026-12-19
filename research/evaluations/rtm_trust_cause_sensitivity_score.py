"""R1762. Grade frozen sensitivity reads and validate the exact path expectation."""

import json
import sys

import numpy as np
import rtm_trust_cause_sensitivity as fit
import rtm_trust_cause_source_timing as timing
import torch

reader = fit.reader
study = fit.grade.study
score = study.trial.grade.score


def load(lock, path=fit.PATH, importance=None, input_contract=None):
    assert reader.sha(path) == lock
    load_inputs, training_source, held_source = input_contract or (
        fit.inputs,
        fit.LOCK,
        fit.data.limit.SOURCE,
    )
    train, held, _, _ = load_inputs()
    a, b = fit.masks(train)
    _, y, order = fit.net.base.training()
    with np.load(path, allow_pickle=False) as f:
        assert tuple(f["names"]) == fit.ARMS
        assert str(f["training"]) == training_source and str(f["held"]) == held_source
        assert str(f["policy"]) == fit.POLICY
        np.testing.assert_array_equal(f["trainMask"], a)
        np.testing.assert_array_equal(f["heldMask"], b)
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        np.testing.assert_array_equal(f["order"], order)
        assert f["checks"].shape == (6,) and f["checks"].max() <= 1e-8
        assert f["losses"].shape == (5, 512) and np.isfinite(f["losses"]).all()
        assert f["matrix"].shape == (5, 2, 8, 8) and np.isfinite(f["matrix"]).all()
        assert (f["firstGrad"] > 0).all()
        p = f["prob"]
        assert (
            p.shape == (len(fit.ARMS), 2, 256, 64)
            and p.min() >= 0
            and p.max() <= 1 + 1e-12
        )
        for k in ("no_episode", "no_relation"):
            np.testing.assert_allclose(
                p[fit.ARMS.index(k)], held[3][:2], rtol=0, atol=1e-10
            )
        trainingLoss = f["losses"].reshape(5, 2, 256).mean(-1)
    tm = fit.moments(fit.coefficients(train[1], train[2], a))
    untrained = fit.expected(torch.from_numpy(train[3][:2].reshape(2, -1)), y, tm)
    if importance is not None:
        untrained = untrained * importance
    return (
        p,
        b,
        {
            "off": float(untrained.mean()),
            "epochs": dict(zip(fit.net.KINDS, trainingLoss.tolist(), strict=True)),
        },
    )


def losses(p, y, a):
    m = fit.moments(a)
    result = {}
    err = 0.0
    for k, v in zip(fit.ARMS, p, strict=True):
        full = (
            (v[0, ..., None] - y[..., None] + a * (v[1] - v[0])[..., None]) ** 2
        ) @ fit.early.MASS
        fast = fit.expected(
            torch.from_numpy(v.reshape(2, -1)), torch.from_numpy(y.ravel()), m
        )
        err = max(err, float(abs(fast.numpy().reshape(y.shape) - full).max()))
        result[k] = full
    assert err < 1e-12
    return result, err


def grade(values, valid, phase, novel, ref, states):
    counts = study.trial.grade.prev.previous.old.earlier.score.draws()
    masks = {k: phase == j for j, k in enumerate(score.NAMES)}
    masks["novel"] = np.broadcast_to(novel[:, None], phase.shape)
    masks["all"] = np.ones_like(phase, bool)
    out = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        sl = slice(start, start + 128)
        good = valid[sl]
        assert (good.reshape(4, 2, 16).sum(-1) == 8).all()

        def take(x, sl=sl, good=good):
            return x[sl][good].reshape(4, 2, 8, 64)

        brier = {k: float(take(v).mean()) for k, v in values.items()}
        before = ref[name]["brier"]
        previous = states[name]["brier"]["direct"]
        assert abs(brier["no_episode"] - before["direct"]) < 1e-12
        assert abs(brier["no_relation"] - previous[0]) < 1e-12
        main = values["internal"]
        vs = {
            k: score.compare(take(v - main), take(masks["all"]), counts)
            for k, v in values.items()
            if k != "internal"
        }
        delta = values["no_episode"] - main
        groups = {
            k: score.compare(take(delta), take(mask), counts)
            for k, mask in masks.items()
        }
        mismatch = float(delta[sl][~good].mean())
        safe = mismatch >= 0 and all(
            v["n"] > 0 and v["gain"] >= 0
            for k, v in groups.items()
            if k not in ("all", "unaffected")
        )
        prior = {k: v - brier["internal"] for k, v in before.items()}
        stateGain = [v - brier["internal"] for v in previous]
        matched = all(
            score.better(vs[k]) for k in ("direct", "no_episode", "no_relation")
        )
        win = (
            min([v["gain"] for v in vs.values()] + list(prior.values()) + stateGain)
            >= 0.0005
        )
        out[name] = {
            "brier": brier,
            "vs": vs,
            "groups": groups,
            "mismatch": mismatch,
            "safe": safe,
            "vs1749": prior,
            "vs1756": stateGain,
            "matched": matched,
            "pass": bool(win and matched and safe),
        }
    return out


def report(lock, path=fit.PATH, importance=None, previous=None, input_contract=None):
    p, b, train = load(lock, path, importance, input_contract)
    _, index, y, valid, groups, states = timing.inputs()
    budget, ref, arms = groups[1]
    assert budget == 3
    np.testing.assert_array_equal(b, arms["direct"])
    doc, data = reader.inputs()
    items = doc["entries"]
    phase = []
    for item in items:
        raw = reader.panel.b.fresh.read(fit.grade.audit.seal.target(item["version"]))
        phase.append(fit.grade.audit.trial.decode(item, raw, groups[0][1]["seal"])[1])
    phase = np.stack(phase).reshape(y.shape)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256, -1)[:, 0]
    a = fit.coefficients(index, data[2], b)
    values, err = losses(p, y, a)
    loss, benefit, _ = study.paths(data, y)
    off = fit.grade.realized(loss, benefit, index, b)
    np.testing.assert_allclose(values["no_episode"], off, rtol=0, atol=1e-10)
    if previous is not None:
        old, old_mask = previous
        np.testing.assert_array_equal(old_mask, b)
        costs, _ = losses(old, y, a)
        values["previous"] = costs["internal"]
        values["previous_direct"] = costs["direct"]
    panels = grade(values, valid, phase, novel, ref["panels"], states["3"])
    if previous is not None:
        counts = study.trial.grade.prev.previous.old.earlier.score.draws()
        for name, start in (("usual", 0), ("shifted", 128)):
            idx = np.flatnonzero(valid[start : start + 128]) + start
            d = (values["previous"] - values["internal"])[idx].reshape(4, 2, 8, 64)
            panels[name]["phaseVsPrevious"] = {
                k: score.compare(d, (phase[idx] == j).reshape(d.shape), counts)
                for j, k in enumerate(score.NAMES)
            }
    return {
        "run": 1762,
        "exploratory": True,
        "newTargets": 0,
        "source": lock,
        "training": train,
        "maxError": err,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
