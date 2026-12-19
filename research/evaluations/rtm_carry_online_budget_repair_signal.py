"""R5300. Frozen-scorer interventions with and without threshold recalibration."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_repair_crossed as cross
import torch

from research.runtime import rtm_binding_trust as trust

REG = "899ba1d5623795c0805d80bcf6e74f05e108de7f"
LOCK = "dc11ed45936465c9dd33a245ae42ddd84688c348b2b04828f0b458f99650b11b"
prev = cross.prev
cons = prev.previous
margin = cons.prev
old = cons.old
I = cons.model(0, "I")
D = cons.model(0, "D")
COMMON = cons.model(1, "D")
C = "conditional"
A = "mean"
B = "symmetric"
NAMES = (
    "internal",
    "direct",
    "conditional",
    "mean",
    "symmetric",
    "meanRefit",
    "symmetricRefit",
    "internalDirectCut",
    "directInternalCut",
)
split = trust.split_evidence


def intervene(model, rows, signals, symmetric):
    x, target = split(rows, signals)
    assert target.size(0) == 3 and target.shape[-1] == 4
    replacement = target[..., 2:].mean(0) if symmetric else model.ymu[2:]
    target[..., 2:] = replacement
    with patch.object(trust, "split_evidence", return_value=(x, target)):
        prediction = model(rows, signals)
    # Independent replacement in standardized coordinates, including saturated tanh.
    x, y = split(rows, signals)
    z = (y - model.ymu) / model.ysd
    z[..., 2:] = z[..., 2:].mean(0) if symmetric else 0.0
    r = z - trust.design(x, model.xmu, model.xsd, model.marginal) @ model.weight
    ref = -0.5 * torch.einsum("...i,ij,...j->...", r, model.precision, r)
    torch.testing.assert_close(prediction, ref, rtol=1e-10, atol=1e-10)
    return prediction


def controls(base, rows, signals):
    return {
        name: [
            intervene(model, rows, signals[:, 0, k, 0], name == B)
            for k, model in enumerate(base[I])
        ]
        for name in (A, B)
    }


def prepare():
    _, data, rules = cons.prepare()
    x, signals, _, _ = old.ctx.train_rows()
    base = old.ctx.fit(x, signals, True)
    assert old.ctx.run.KINDS[0] == "internal"
    # Enriched records retain the full gaps. These dummy votes are never fed to the posterior.
    cuts = {key: [0.0] * 5 for key in (A, B)}
    with patch.object(old.margin, "scores", controls):
        archive, _ = margin.records(base, cuts, True)
        changed, _ = margin.records(base, cuts, False)
    refit = {
        (name, j): margin.policies(archive, (name, j))[0]
        for name in (A, B)
        for j in range(5)
    }
    for key, (w, v, err) in data.items():
        aw, av, ae = changed[key]
        np.testing.assert_array_equal(w, aw)
        np.testing.assert_array_equal(err, ae)
        v.update(av)
    return data, rules, refit


def compute(w, data, sample, schedule, rules, refit):
    idx, route, u, side = sample
    rates = np.repeat(schedule, 8)
    received = np.where(u < np.repeat(rates, 16), side, 0)
    result = np.zeros((len(NAMES), 16, 3))
    for j in range(5):
        c = COMMON, j
        obs = data[c][idx, route, received]
        common = prev.thresholds(obs, (*rules[c][:3], np.arange(161)))
        rows = [(I, j), (D, j), (C, 0), (A, j), (B, j), (A, j), (B, j), (I, j), (D, j)]
        t = rules[I, j][3]
        d = rules[D, j][3]
        tabs = [t, d, rules[C, 0][3], t, t, refit[A, j], refit[B, j], d, t]
        for i, (row, tab) in enumerate(zip(rows, tabs, strict=True)):
            for h, r in enumerate(rates):
                sl = slice(32 * h, 32 * h + 32)
                ids = common[:, h]
                result[i, h] += (
                    prev.integrate(
                        w[sl], r, data[row][sl], data[c][sl], tab[ids], rules[c][3][ids]
                    )
                    / 5
                )
    return result


def compare(values):
    out = {}
    for key, v in values.items():
        gain = v[:, :, 0].mean(1)
        out[key] = [NAMES[j] for j in range(1, 7) if gain[0] > gain[j] + 1e-12]
    return {
        "wins": out,
        "pass": all(len(v) == 6 for v in out.values()) and len(out) == 4,
    }


@torch.no_grad()
def report():
    p = old.ctx.ROOT / "rtm-autoresearch-5299-repair-crossed.json"
    assert old.transfer.pred.sha(p) == LOCK
    ref = json.loads(p.read_text())
    test, rules, refit = prepare()
    out = {s: {} for s in old.SCENARIOS}
    error = 0.0
    for key, (w, data, err) in test.items():
        sample = old.draw(err, old.SEEDS[0 if key.startswith("usual/") else 1])
        for s, schedule in old.SCENARIOS.items():
            v = compute(w, data, sample, schedule, rules, refit)
            error = max(
                error, float(abs(v[:2] - np.array(ref["blocks"][s][key])[4:]).max())
            )
            out[s][key] = v
    assert error < 1e-12
    return {
        "run": 5300,
        "source": LOCK,
        "registration": REG,
        "exploratory": True,
        "metrics": cons.FIELDS[:3],
        "methods": NAMES,
        "error": error,
        "draws": old.TRIALS,
        "seeds": old.SEEDS,
        "refit": {
            str(k): [float(v) if np.isfinite(v) else None for v in t]
            for k, t in refit.items()
        },
        **compare(out["rare"]),
        "blocks": {
            s: {k: v.tolist() for k, v in group.items()} for s, group in out.items()
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
