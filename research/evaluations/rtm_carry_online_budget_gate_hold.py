"""R5129. Learn when to retain the first belief after an additional observation."""

import json
import math
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_gate_mix as mix
import torch

fit = mix.fit
robust = mix.robust
REG = "43e3300721f4c41aadd3b305c18a007eb5ef25d7"
SOURCE = "354a2e1f68796e230fe3722f4b64ac3c2aca8be3a7b70b7060611895f7b11096"
ORACLE = "302d93e7128ce727b8123a58d3b792dd133234196ef7d5787857f08ca24e71f7"


class RetentionGate(fit.RevisionGate):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.weight = torch.nn.Parameter(torch.zeros(11, 2, dtype=torch.float64))

    @staticmethod
    def probabilities(x, weight):
        first, second = (x @ weight).split(1, dim=-1)
        h = (first - math.log(9)).sigmoid()
        fraction = second.sigmoid()
        zero = torch.zeros_like(h)
        return torch.cat(
            (h, zero, zero, zero, (1 - h) * (1 - fraction), zero, (1 - h) * fraction),
            dim=-1,
        )


def check(main):
    gate = RetentionGate()
    assert gate.weight.numel() == 22
    x = torch.linspace(-0.6, 0.8, 33, dtype=torch.float64).reshape(3, 11)
    assert torch.autograd.gradcheck(lambda w: gate.probabilities(x, w), (gate.weight,))
    common = x[:, :7].clone()
    common[:, 3] = torch.tensor([0, 1, 0])
    prev = x[:, 7:9]
    current = x[:, 9:].clone().requires_grad_()
    outputs = torch.linspace(0.02, 0.96, 18, dtype=torch.float64).reshape(3, 6)
    p = x[:, 0].sigmoid()
    actual = gate(common, prev, current, p, outputs)
    torch.testing.assert_close(actual, 0.1 * p + 0.9 * outputs[:, [3, 5]].mean(1))
    with torch.no_grad():
        gate.weight[9:] = 0.5
    gradient = torch.autograd.grad(
        gate(common, prev, current, p, outputs).sum(), current
    )[0]
    assert not gradient[[0, 2]].any() and gradient[1].abs().min() > 0
    gate = RetentionGate()
    peak = 0.0
    for i in range(8):
        with np.load(fit.data.path(i)) as z:
            panel = mix.conditional.prepare(z, main[:24])
            row, key = z["group"].T
            live = z["common"][row, 2:4].astype(bool).any(1)
            b, c = z["b"], z["c"]
            direct = 0.45 * (b[:, 3] + b[:, 5]) - 0.45**2 * (
                c[:, 3, 3] + c[:, 5, 5] + c[:, 3, 5] + c[:, 5, 3]
            )
            sums = np.bincount(key[live], direct[live], minlength=24)
        features = fit.features(panel, 0, "internal")
        values, _ = fit.evaluate(panel, features, gate.weight)
        peak = max(peak, float(abs(sums - values).max()))
    assert peak < 1e-12
    return peak


def report():
    src = fit.t.path("5127-gate-mix.json")
    oracle = fit.t.path("5128-gate-oracle.json")
    assert fit.t.sha(src) == SOURCE and fit.t.sha(oracle) == ORACLE
    previous = json.loads(src.read_text())
    guards = json.loads(oracle.read_text())["impossible"]
    assert len(guards) == 4
    idx = [previous["keys"].index(k) for k in guards]
    main = np.array([k.endswith("/all") for k in previous["keys"]])
    with patch.multiple(mix, MixGate=RetentionGate, check=lambda m, h: check(m)):
        d = mix.report()
    d["initialError"] = d.pop("halfError")
    d["envelope"] = d["source"]
    assert d["keys"] == previous["keys"]
    for arm, r in d["results"].items():
        old, cur = (
            np.array(doc["scores"][arm]["internal"]["means"]) for doc in (previous, d)
        )
        r["conditionalGain"] = r["priorGain"]
        r["priorGain"] = float(old[main].mean())
        r["formerForced"] = old[idx].tolist()
        r["nowForced"] = cur[idx].tolist()
        r["wins"]["mixture"] = int(((cur - old)[main] > fit.TOL).sum())
        r["ties"]["mixture"] = int((abs((cur - old)[main]) <= fit.TOL).sum())
        r["pass"] = not r["losses"] and min(r["wins"].values()) == 8
    d.update(registration=REG, run=5129, source=SOURCE, oracle=ORACLE, guards=guards)
    return d


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(4)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
