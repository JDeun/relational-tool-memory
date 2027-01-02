"""R5127. Train only the post-observation mixing probability around a fixed half."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_gate_conditional as conditional
import rtm_carry_online_budget_gate_envelope as envelope
import torch

fit = conditional.fit
robust = conditional.robust
REG = "db28cf20c51e7a7679d6f699c8ba564f063ec2cb"
MIX = "5e2e39e32f3f3a235b01db359b15a283323352db31e2e66cb41e20d087d492ab"


class MixGate(fit.RevisionGate):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.weight = torch.nn.Parameter(torch.zeros(11, 1, dtype=torch.float64))

    @staticmethod
    def probabilities(x, weight):
        fraction = (x @ weight).sigmoid()
        zero = torch.zeros_like(fraction)
        return torch.cat((zero, zero, zero, zero, 1 - fraction, zero, fraction), dim=-1)


def check(main, half):
    gate = MixGate()
    assert sum(a.numel() for a in gate.parameters()) == 11
    x = torch.linspace(-0.6, 0.8, 33, dtype=torch.float64).reshape(3, 11)
    assert torch.autograd.gradcheck(lambda w: gate.probabilities(x, w), (gate.weight,))
    active = x[:, :7].clone()
    active[:, 3] = torch.tensor([0, 1, 0])
    prev = x[:, 7:9]
    other = x[:, 9:].clone().requires_grad_()
    obs = gate.features(active, prev, other)
    grad = torch.autograd.grad(obs.sum(), other)[0]
    assert not grad[[0, 2]].any() and (grad[1] == 1).all()
    outputs = torch.linspace(0.02, 0.96, 18, dtype=torch.float64).reshape(3, 6)
    torch.testing.assert_close(
        gate(active, prev, other, x[:, 0], outputs), outputs[:, [3, 5]].mean(1)
    )
    rows = []
    for i in range(8):
        with np.load(fit.data.path(i)) as z:
            panel = conditional.prepare(z, main[:24])
        feats = fit.features(panel, 0, "internal")
        values, _ = fit.evaluate(panel, feats, gate.weight)
        rows.append(values)
    error = float(abs(np.stack(rows).reshape(2, 4, 24).mean(1).ravel() - half).max())
    assert error < 1e-12
    return error


def report():
    src = fit.t.path("5125-gate-envelope.json")
    previous = fit.t.path("5056-gate-conditional.json")
    baseline = fit.t.path("5055-gate-wait.json")
    assert fit.t.sha(src) == MIX and fit.t.sha(previous) == envelope.gate.LOCK
    assert fit.t.sha(baseline) == envelope.WAIT
    env, old, wait = [json.loads(p.read_text()) for p in (src, previous, baseline)]
    assert env["keys"] == old["keys"] == wait["keys"]
    main = np.array([k.endswith("/all") for k in env["keys"]])
    half = np.array(env["coefficients"]) @ np.array([1.0, 0.5, -0.25])
    with patch.object(fit, "RevisionGate", MixGate):
        error = check(main, half)
    checks = []
    with (
        patch.multiple(
            fit,
            prepare=conditional.prepare,
            learn=robust.train_folds(torch.from_numpy(main), checks),
            RevisionGate=MixGate,
        ),
        patch.object(robust, "RevisionGate", MixGate),
    ):
        doc = fit.report(fit.t.ROOT)
    assert doc["keys"] == old["keys"] and doc["checks"] == old["checks"]
    for arm, r in doc["results"].items():
        cur = np.array(doc["scores"][arm]["internal"]["means"])
        removed = np.array(doc["scores"][arm]["relationOff"]["means"])
        others = wait["scores"]["observed"]["5052/" + arm]
        controls = {
            k: np.array(others[k])
            for k in (
                "fixedOnly",
                "wait/retain",
                "wait/odds",
                "wait/outcome",
                "wait/fixed",
            )
        }
        controls.update(
            half=half, conditional=np.array(old["scores"][arm]["internal"]["means"])
        )
        for key, v in controls.items():
            diff = cur[main] - v[main]
            r["wins"][key] = int((diff > fit.TOL).sum())
            r["ties"][key] = int((abs(diff) <= fit.TOL).sum())
        r["joint"] = int((cur[main] > np.maximum(half, removed)[main] + fit.TOL).sum())
        r["priorGain"] = old["results"][arm]["gain"]
        r["worst"] = float(max(0, -cur[~main].min()))
        r["pass"] = not r["losses"] and min(r["wins"].values()) == 8
    doc.update(
        run=5127,
        registration=REG,
        source=MIX,
        baseline=envelope.gate.LOCK,
        uniformError=max(checks),
        halfError=error,
        checksRun=len(checks),
    )
    return doc


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(4)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
