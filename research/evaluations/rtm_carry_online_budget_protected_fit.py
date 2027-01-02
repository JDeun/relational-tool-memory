"""R3857-3868. Optimize the worst training margin over full and vulnerable segments."""

import json

import numpy as np
import rtm_carry_online_budget_direction_fit as prior
import torch

joint = prior.joint
score = prior.score
ROOT = joint.ROOT
PATH = ROOT / "rtm-autoresearch-3836-direction-fit.json"
LOCK = "843a1edf8b018ba6339f9a250db9651f4ef36381d78ccf79d0343683acdfd5a9"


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
            parts.append((ids, d, r, w * mult * 1e6 / 5))
    keys, delta, residual, mass = [
        np.concatenate(z, axis=-1) for z in zip(*parts, strict=True)
    ]
    b = mass * (2 * delta * residual)
    c = mass * delta**2

    def literal(x):
        return mass @ (residual**2 - (residual - delta * x) ** 2)

    target = np.zeros(5)
    target[0] = literal(1)[0]
    np.testing.assert_allclose(literal(1), (b - c).sum(-1), rtol=0, atol=1e-8)
    return keys, b, c, target, literal, counts


def train():
    ordinary, audit = prior.fit()
    keys, b, c, target, literal, counts = objectives()
    tables = []
    details = {}
    for name, key, previous in zip(joint.NAMES, keys, ordinary, strict=True):
        cells, pos = np.unique(key, return_index=True)
        table = np.full(len(previous), 0.8)

        def evaluate(x, table=table, cells=cells, pos=pos, key=key):
            table[cells] = x[pos]
            np.testing.assert_array_equal(table[key], x)
            return literal(x) - target

        outcome = joint.solve(key, b, c, target, evaluate)
        trained = literal(table[key]) - target
        raw = literal(previous[key]) - target
        np.testing.assert_allclose(trained, outcome["margins"], atol=1e-8, rtol=0)
        assert raw.min() <= outcome["upper"] + 1e-8 and trained[0] <= raw[0] + 1e-8
        outcome["originalMargins"] = raw.tolist()
        outcome["maxShift"] = float(abs(table - previous).max())
        details[name] = outcome
        tables.append(table)
    return tables, details, counts, audit, target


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
        "run": 3868,
        "registration": "24f44b91",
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
        "pass": ok,
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
