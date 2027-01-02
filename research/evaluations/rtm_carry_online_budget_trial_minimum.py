"""R3869-3880. Keep the five training trials separate in the worst-case objective."""

import json

import numpy as np
import rtm_carry_online_budget_direction_fit as prior
import torch

joint = prior.joint
score = prior.score
ROOT = joint.ROOT
PATH = ROOT / "rtm-autoresearch-3868-protected-fit.json"
LOCK = "a8ad22f45370d2251398d65059a3e5c2e13a67b8d89dd84e95925e8765bd8e18"


def objectives():
    labels = score.prior.cause.fit.prev.load()
    phases = score.prior.cause.data.PHASES
    data, _ = prior.dual.fit.inputs()
    parts = []
    counts = []
    for i in range(5):
        mask = dict(zip(phases, labels["masks"][i], strict=True))
        changed = mask["change"] & (np.arange(256)[:, None] >= 128)
        returned = mask["matchedReturn"] & (np.arange(256)[:, None] < 128)
        assert changed.any() and returned.any() and mask["all"].all()
        counts.append([int(changed.sum()), int(returned.sum())])
        with np.load(prior.dual.base.calibration.past.output(i)) as z:
            ab = z["cross"][0]
        u = data["arrival"][i]
        for t in range(2):
            start = np.where(np.arange(64) >= u[:, None, None], ab[t], 0.0)
            ids, d, r, w, h, k = prior.observations(
                data["first"][i, t],
                data["second"][i, t],
                start,
                data["weight"][i, t, 0],
                data["targets"][i],
                u,
                data["nextStep"][i],
            )
            mult = np.zeros((5, len(d)))
            mult[0] = 1 / (2 * 256 * 64)
            mult[1 + t] = changed[h, k] / changed.sum()
            mult[3 + t] = returned[h, k] / returned.sum()
            parts.append((ids, d, r, w * mult * 1e6))
    return parts, counts


def moments(parts, j, size):
    b = np.zeros((25, size))
    c = np.zeros_like(b)
    for i, (keys, d, r, m) in enumerate(parts):
        for f in range(5):
            pos = i // 2 * 5 + f
            b[pos] += np.bincount(keys[j], 2 * m[f] * r * d, minlength=size)
            c[pos] += np.bincount(keys[j], m[f] * d**2, minlength=size)
    target = np.zeros(25)
    target[::5] = (b - c)[::5].sum(1)

    def raw(beta):
        gain = np.zeros((5, 5))
        for i, (keys, d, r, m) in enumerate(parts):
            gain[i // 2] += m @ (r**2 - (r - beta[keys[j]] * d) ** 2)
        return gain.ravel() - target

    return b, c, target, raw


def maximize(b, c, target, raw):
    def values(x):
        return b @ x - c @ (x * x) - target

    def best(w):
        x = joint.optimum(b, c, w)
        x[~c.any(0)] = 0.8
        return x

    w = np.full(25, 1 / 25)
    lower, upper = -np.inf, np.inf
    for it in range(2000):
        beta = best(w)
        g = values(beta)
        if (w @ g) < upper:
            witness = w.copy()
            upper = float(w @ g)
        if g.min() > lower:
            candidate = beta.copy()
            lower = float(g.min())
        if upper - lower < 1e-7:
            break
        i = np.where(w > 1e-13, g, -np.inf).argmax()
        j = g.argmin()
        if i == j:
            break
        shift = np.eye(25)[j] - np.eye(25)[i]
        left, right = 0.0, w[i] - 1e-14
        for _ in range(36):
            mid = (left + right) / 2
            if shift @ values(best(w + mid * shift)) < 0:
                left = mid
            else:
                right = mid
        w += left * shift
        assert w.min() >= 0 and abs(w.sum() - 1) < 1e-12
    cert = joint.certify(b, c, target, witness)
    check = raw(candidate)
    error = max(abs(cert - upper), abs(check - values(candidate)).max())
    assert error < 1e-8 and check.min() <= cert + 1e-8
    return candidate, {
        "iterations": it + 1,
        "cells": int(c.any(0).sum()),
        "weights": witness.tolist(),
        "margins": check.reshape(5, 5).tolist(),
        "lower": float(check.min()),
        "upper": cert,
        "error": float(error),
    }


def train():
    prior.dual.prepare()
    assert joint.fallback.previous.sha(PATH) == LOCK
    previous = json.loads(PATH.read_text())
    parts, counts = objectives()
    assert counts == previous["counts"]
    tables = []
    details = {}
    errors = []
    for j, (name, size) in enumerate(zip(joint.NAMES, prior.SIZES, strict=True)):
        b, c, target, raw = moments(parts, j, size)
        np.testing.assert_allclose(
            target.reshape(5, 5).mean(0), previous["trainingTargets"], rtol=0, atol=1e-8
        )
        old = np.array(previous["development"][name]["beta"])
        before = raw(old).reshape(5, 5)
        error = float(abs(before.mean(0) - previous["fit"][name]["margins"]).max())
        assert error < 1e-8
        errors.append(error)
        table, info = maximize(b, c, target, raw)
        info["priorMargins"] = before.tolist()
        assert before.min() <= info["upper"] + 1e-8
        tables.append(table)
        details[name] = info
    return tables, details, counts, errors, target


def report():
    tables, details, counts, audit, target = train()
    assert joint.fallback.previous.sha(PATH) == LOCK
    previous = json.loads(PATH.read_text())
    ref = json.loads(joint.PATH.read_text())
    assert joint.fallback.previous.sha(joint.PATH) == prior.LOCK
    keys, b, c, goal, direct = joint.material(ref, False)
    rows = {}
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n, p, q, w, y, v, *_ = panel
        num, lock = score.factor.alignment.SOURCES[i]
        source = ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert joint.fallback.previous.sha(source) == lock
        with np.load(source) as z:
            u = z["steps"][:, 5] + 2
        cross = score.study.cross_predictions(i)[0]
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            ids, d, r, m, h, k = prior.observations(p[t], q[t], cross[t], w[t], y, u, v)
            rates = np.stack(
                [table[key] for table, key in zip(tables, ids, strict=True)]
            )
            g = m * (r**2 - (r - rates * d) ** 2)
            for j, env in enumerate(("usual", "shifted")):
                for part, mask in meta[2].items():
                    active = mask & (np.arange(256)[:, None] // 128 == j)
                    rows[f"{n}/{env}/{schedule}/{part}"] = (
                        g[:, active[h, k]].sum(1) / active.sum() * 1e6
                    ).tolist()
    assert len(rows) == 72 and set(rows) == set(previous["rows"])
    full = np.array([v for k, v in rows.items() if k.endswith("/all")])
    scores = {}
    for i, (name, table, key) in enumerate(zip(joint.NAMES, tables, keys, strict=True)):
        x = table[key]
        values = np.r_[
            full[:, i].reshape(3, 4).mean(1),
            [rows[f"3456/shifted/{s}/change"][i] for s in score.factor.seal.SCHEDULES],
        ]
        err = max(
            abs(values - goal - direct(x)).max(),
            abs(b @ x - c @ (x * x) - values).max(),
        )
        assert err < 1e-8
        scores[name] = {
            "values": values.tolist(),
            "beta": table.tolist(),
            "maxError": float(err),
        }
    diff = np.array(
        [v[4] - previous["rows"][k][4] for k, v in rows.items() if k.endswith("/all")]
    )
    wins = int((diff > 1e-8).sum())
    ok = wins >= 8 and min(np.array(scores["direction"]["values"]) - goal) >= 0
    doc = {
        "run": 3880,
        "registration": "6b76a656",
        "prior": LOCK,
        "methods": joint.NAMES,
        "fit": details,
        "counts": counts,
        "fitChecks": audit,
        "trainingTargets": target.tolist(),
        "developmentTargets": goal.tolist(),
        "development": scores,
        "rows": rows,
        "differences": diff.tolist(),
        "wins": wins,
        "pass": bool(ok),
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
