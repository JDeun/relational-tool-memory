"""R5137. Exact feasibility for a constant scale before the next observation."""

import json

import numpy as np
import rtm_carry_online_budget_gate_envelope as envelope
import rtm_carry_online_budget_gate_strength as strength
import torch

trial, forecast, seal = strength.trial, strength.forecast, strength.seal
REG = "a61a4f91cbd00fde745fe37b50ac964695a3af78"
LOCK = "6a715343eee50df8868263ebe513322862aa326b51dbbcd3d7ba16564cfedf7c"
PAIRS = [(a, "internal", "immediate") for a in range(3)] + [
    (0, "waitF", "F"),
    (0, "waitOdds", "odds"),
]
NAMES = (*forecast.CANDIDATES, "F", "odds")


def evaluate(i, doc, labels, record, ref):
    y, masks = labels
    prob, _ = forecast.inputs(i, doc)
    weights = forecast.coefficients(i)
    values = forecast.duration.verify(i)
    rows = {}
    errors = []
    hashes = []
    for t, schedule in enumerate(forecast.SCHEDULES):
        p = doc["one"][t]
        error = y[:, None] - p
        totals = np.zeros((4, 5, 256, 64))
        for step in forecast.changes(doc, t, prob[t], values, weights):
            hashes.append(forecast.raw.digest(p + step))
            assert hashes[-1] == record["hashes"][len(hashes) - 1]
            wait, now = [
                np.stack(
                    [step[a, forecast.METHODS.index(pair[k])] for a, *pair in PAIRS]
                )
                for k in (0, 1)
            ]
            assert np.logical_or(wait == 0, wait == now).all()
            for j, z in enumerate((wait, (wait + now) * 0.5, now, now - wait)):
                value = z * z if j == 3 else error**2 - (error - z) ** 2
                totals[j] += (value * doc["prob"][t, :, :, None]).sum(-2) / 5
        for j, env in enumerate(trial.score.ENVS):
            sl = slice(j * 128, (j + 1) * 128)
            for part, mask in masks.items():
                key = f"{env}/{schedule}/{part}"
                start, mid, end, curvature = totals[:, :, sl][:, :, mask[sl]].mean(-1)
                assert curvature.min() >= 0
                target = ref["rows"][key]["means"]
                for h, (a, w, n) in enumerate(PAIRS):
                    errors.extend(
                        [
                            abs(start[h] - target[a][forecast.METHODS.index(w)]),
                            abs(end[h] - target[a][forecast.METHODS.index(n)]),
                        ]
                    )
                errors.append(
                    abs(start * 0.5 + end * 0.5 + curvature * 0.25 - mid).max()
                )
                rows[key] = np.stack(
                    [start, end - start + curvature, curvature], axis=1
                )
    assert len(hashes) == 10 and hashes == record["hashes"] and len(rows) == 24
    assert max(errors) < 1e-12
    return rows, float(max(errors))


def report():
    assert seal.sha(strength.SOURCE) == LOCK
    ref = json.loads(strength.SOURCE.read_text())
    items, key, docs = seal.load()
    assert ref["seal"] == key
    with trial.trial_context():
        head, sources, labels = trial.prior.outcomes(items, key)
    assert (
        head == ref["publication"]
        and {str(k): v for k, v in sources.items()} == ref["sources"]
    )
    records = json.loads(seal.SEAL.read_text())["predictions"]
    panels, errors = zip(
        *(
            evaluate(i, *args)
            for i, args in enumerate(
                zip(docs, labels, records, ref["panels"], strict=True)
            )
        ),
        strict=True,
    )
    keys = sorted(ref["means"])
    main = np.array([k.endswith("/all") for k in keys])
    assert main.sum() == 4 and len(keys) == 24
    coeff = np.mean([[p[k] for k in keys] for p in panels], axis=0)
    assert coeff.shape == (24, 5, 3)
    baseline = coeff[:, -1] @ np.array([1.0, 1.0, -1.0])
    mean = baseline[main].mean()
    floor = min(0, baseline[~main].min())
    guards = [k for k in keys if not k.endswith("/all")]
    results = {}
    for i, name in enumerate(NAMES):
        poly = coeff[:, i, :]
        avg = poly[main].mean(0)
        total = np.vstack((avg, poly[~main]))
        targets = np.r_[mean, np.full(20, floor)]
        best = envelope.solve(["average", *guards], total, targets)
        safe = envelope.solve(guards, poly[~main], np.zeros(20))
        assert avg[2] > 0
        s = float(np.clip(avg[1] / (2 * avg[2]), 0, 1))
        results[name] = {
            "vsOdds": best,
            "safe": safe,
            "bestScale": s,
            "bestMean": float(avg @ [1, s, -s * s]),
            "atMean": envelope.solve(["average"], avg[None, :], [mean]),
            "atWorst": envelope.solve(guards, poly[~main], targets[1:]),
            "coefficients": poly.tolist(),
        }
    assert (
        results["odds"]["vsOdds"]["feasible"]
        and results["odds"]["vsOdds"]["upper"] == 1
    )
    return {
        "run": 5137,
        "registration": REG,
        "source": LOCK,
        "keys": keys,
        "targetMean": float(mean),
        "targetFloor": float(floor),
        "maxError": max(errors),
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
