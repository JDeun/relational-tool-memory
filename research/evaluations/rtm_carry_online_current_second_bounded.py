"""R3223–3226. Capped comparisons with exact conditional execution."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_second_skip as gate
import torch

a = gate.a
prior = gate.prior
SEEDS = (322601, 322602)
ORIGINAL = a.load
SOURCE = "92fed9f05dcdbe3dcb00faab72b00c50b861d6e26177c94a75cab132dc99ba2b"


def inputs(lock):
    assert lock == gate.LOCK
    scores, gain, masks = ORIGINAL(lock)
    raw = gate.trial.load(a.data.SCORES)
    scores[:, -1] = scores[:, a.TARGET]
    for k in gate.trial.pair.KINDS:
        scores[:, a.NAMES.index(k)] = raw[k]
    return scores, gain, masks


def decisions(scores):
    left = scores[:, a.I, :, None]
    right = scores[:, a.J, None, :]
    d = gate.margin(left[a.BASE]) - gate.margin(right[a.BASE])
    active = abs(d) <= gate.CAP
    sides = np.sign(left - right)
    for k in gate.trial.pair.KINDS:
        j = a.NAMES.index(k)
        expected = gate.decide(d, left[j], right[j])
        selected = np.sign(d)
        u, v = np.broadcast_arrays(left[j], right[j])
        selected[active] = gate.decide(d[active], u[active], v[active])
        np.testing.assert_array_equal(selected, expected)
        sides[j] = selected
    cost = (active @ a.W @ a.W).mean()
    return (sides + 1) * 0.5, cost


def report(lock, read):
    assert gate.model.sha(gate.PATH) == read
    path = gate.PATH.with_name("rtm-autoresearch-3218-second-exhaustive.json")
    assert gate.model.sha(path) == SOURCE
    previous = json.loads(path.read_text())
    with np.load(gate.PATH) as f:
        assert str(f["source"]) == a.data.SCORES
        d = f["b"][:, 0] - f["b"][:, 1]
        np.testing.assert_array_equal(f["active"], abs(d) <= gate.CAP)
        for k in ("internal", "direct"):
            np.testing.assert_array_equal(f[k + "_skip"], f[k + "_all"])
        live = int(f["active"].sum())
    costs = []

    def group(scores, gain):
        win, cost = decisions(scores)
        costs.append(cost)
        return a.integrate(scores, gain, win)

    with (
        patch.object(a, "group", group),
        patch.object(a, "load", inputs),
        patch.object(prior, "SEEDS", SEEDS),
    ):
        doc = prior.report(lock)
    rates = np.asarray(costs).reshape(6, 2, 2, 4).mean(-1)
    for key, r in (("five", rates[:5]), ("pilot", rates[5:])):
        doc[key]["readRate"] = {
            f"{env}/{s}": float(r[:, t, i].mean())
            for i, env in enumerate(prior.ENVS)
            for t, s in enumerate(prior.SCHEDULES)
        }
        for tag, row in doc[key]["rows"].items():
            ref = previous[key]["rows"][tag]["mean"]
            for k in (*gate.trial.pair.BASE, "previous"):
                assert (
                    abs(row["mean"][k] - ref["internal" if k == "previous" else k])
                    < 1e-15
                )
    return {
        **doc,
        "run": 3226,
        "timingInput": read,
        "livePairs": live,
        "cap": gate.CAP,
        "scale": gate.SCALE,
        "previous": SOURCE,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, allow_nan=False))
