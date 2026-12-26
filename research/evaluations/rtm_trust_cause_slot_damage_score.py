"""R1790. Does a higher relative attention share identify useful past evidence?"""

import json
import sys

import numpy as np
import rtm_trust_cause_sensitivity_score as audit
import rtm_trust_cause_slot_damage as trial
import torch

fit, reader = trial.fit, trial.reader
CUT = 1e-12


def losses(p, margin, a, y):
    assert p.shape == (3, 2, len(y)) and margin.shape == (2, 2, len(y))
    assert np.isin(y, [0, 1]).all() and 0 <= p.min() <= p.max() <= 1 + 1e-12
    assert np.isfinite(margin).all() and abs(margin).max() <= 1
    mass = fit.early.MASS
    assert a.shape == (len(y), len(mass)) and 0 <= a.min() <= a.max() <= 1
    coeff = a @ mass
    m = fit.moments(a)

    def cost(v):
        fast = fit.expected(torch.from_numpy(v), torch.from_numpy(y), m).numpy()
        slow = ((v[0, :, None] + a * (v[1] - v[0])[:, None] - y[:, None]) ** 2) @ mass
        np.testing.assert_allclose(fast, slow, atol=1e-12, rtol=0)
        return fast

    ignore = p[2]
    values = {}
    for i, name in enumerate(("correct", "damaged")):
        keep = p[i]
        gate = margin[i] > CUT
        selected = np.where(gate, keep, ignore)
        oracle = np.where(y == 1, np.maximum(keep, ignore), np.minimum(keep, ignore))
        rates = (1 - coeff) * gate[0] + coeff * gate[1]
        row = {
            "use": cost(keep),
            "drop": cost(ignore),
            "select": cost(selected),
            "oracle": cost(oracle),
            "rate": rates,
        }
        assert all(
            (row["oracle"] <= row[k] + 1e-12).all() for k in ("use", "drop", "select")
        )
        values[name] = row
    values["half"] = {
        k: (values["correct"][k] + values["damaged"][k]) / 2 for k in values["correct"]
    }
    return values


def report(lock):
    assert reader.sha(trial.PATH) == lock
    _, index, y, valid, groups, _ = audit.timing.inputs()
    _, d = reader.inputs()
    np.testing.assert_array_equal(index, d[1])
    eligible = index >= 2
    with np.load(trial.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["eligible"], eligible)
        assert tuple(f["sources"]) == (trial.trial.OLD, trial.LOCK)
        assert f["errors"].max() <= 1e-10
        p, delta = f["prob"], f["margin"]
    for i, (path, ref) in enumerate(
        ((trial.trial.original.PATH, trial.trial.OLD), (trial.trial.PATH, trial.LOCK))
    ):
        assert reader.sha(path) == ref
        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_allclose(
                p[i, 0], f["prob"][0][:, eligible], rtol=0, atol=1e-10
            )
            np.testing.assert_array_equal(f["heldMask"], groups[1][2]["direct"])
    a = fit.coefficients(index, d[2], groups[1][2]["direct"])[eligible]
    counts = audit.study.trial.grade.prev.previous.old.earlier.score.draws()
    panels = {}
    for i, mode in enumerate(("plain", "product")):
        values = losses(p[i], delta[i], a, y[eligible])
        panels[mode] = {}
        for name, start in (("usual", 0), ("shifted", 128)):
            ix = np.flatnonzero(valid[start : start + 128]) + start
            mask = eligible[ix].reshape(4, 2, 8, 64)

            def take(v, ix=ix):
                z = np.zeros_like(y, dtype=float)
                z[eligible] = v
                return z[ix].reshape(4, 2, 8, 64)

            table = {}
            for case, row in values.items():

                def gap(k, b, row=row, mask=mask, take=take):
                    return audit.score.compare(take(row[k] - row[b]), mask, counts)

                table[case] = {
                    "n": int(mask.sum()),
                    "rate": float(take(row["rate"])[mask].mean()),
                    "loss": {
                        k: float(take(v)[mask].mean())
                        for k, v in row.items()
                        if k != "rate"
                    },
                    "vsUse": gap("use", "select"),
                    "vsDrop": gap("drop", "select"),
                    "keepGain": gap("drop", "use"),
                    "upperVsUse": gap("use", "oracle")["gain"],
                    "upperVsDrop": gap("drop", "oracle")["gain"],
                }
            mix = table["half"]
            table["increasedWhenCorrect"] = (
                table["correct"]["rate"] > table["damaged"]["rate"]
            )
            table["pass"] = all(audit.score.better(mix[k]) for k in ("vsUse", "vsDrop"))
            table["excluded"] = (
                min(mix["upperVsUse"], mix["upperVsDrop"]) + 1e-12 < 0.0005
            )
            panels[mode][name] = table
    return {
        "run": 1790,
        "source": lock,
        "newTargets": 0,
        "exploratory": True,
        "panels": panels,
        "higherWhenCorrect": all(
            r["increasedWhenCorrect"] for r in panels["product"].values()
        ),
        "pass": all(r["pass"] for r in panels["product"].values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
