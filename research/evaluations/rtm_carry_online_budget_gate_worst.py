"""R5052. Train the same gate with a smooth worst-group objective."""

import json
import math
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_gate_fit as fit
import torch
from rtm_revision_gate import RevisionGate

REG = "a399cab4cf15296febdb0a79cb52af29684b95e6"
LOCK = "344865cc8c11ecb719ccd3796cd157322c137e82b9619842e2757eeab553213d"
TAU = 2e-5


def objective(loss, main):
    guards = loss[~main]
    assert len(guards) == 40 and len(loss) == 48
    worst = TAU * (torch.logsumexp(guards / TAU, 0) - math.log(len(guards)))
    return 0.75 * loss[main].mean() + 0.25 * worst


def slope_check(main):
    x = (torch.arange(48, dtype=torch.float64).sin() * 0.0004).requires_grad_()
    grad = torch.autograd.grad(objective(x, main), x)[0]
    dx = torch.eye(48, dtype=torch.float64) * 1e-9
    slopes = torch.stack(
        [
            (objective(x.detach() + d, main) - objective(x.detach() - d, main)) / (2e-9)
            for d in dx
        ]
    )
    error = float((grad - slopes).abs().max())
    assert error < 1e-8 and abs(grad.sum() - 1) < 1e-12
    return error


def train_folds(main, checks):
    def learn(panels, x, train):
        assert len(train) == 6 and len(set(train)) == 6
        assert sum(i < 4 for i in train) == 3 and {i + 4 for i in train[:3]} == set(
            train[3:]
        )
        gate = RevisionGate()
        opt = torch.optim.Adam(gate.parameters(), lr=0.05)
        X = torch.cat([x[i] for i in train])
        b, c = [torch.cat([panels[i][key] for i in train]) for key in ("b", "c")]
        offset = 0
        groups = []
        keys = []
        for i in train:
            panel = panels[i]
            groups.append(panel["rows"] + offset)
            keys.append(panel["key"] + 24 * (i // 4))
            offset += len(x[i])
        assert offset == len(X)
        groups, keys = torch.cat(groups), torch.cat(keys)
        trace = []
        for iteration in range(80):
            opt.zero_grad(set_to_none=True)
            z = gate.probabilities(X, gate.weight)[..., 1:]
            losses = fit.losses(z[groups], b, c)
            values = X.new_zeros(48).index_add_(0, keys, losses) / 3
            if iteration in (0, 79):
                with torch.no_grad():
                    expected = (
                        sum(
                            fit.losses(part, panels[i]["B"], panels[i]["C"]).sum()
                            for i, part in zip(
                                train, z.split([len(x[i]) for i in train]), strict=True
                            )
                        )
                        / 6
                    )
                    uniform = 0.75 * values[main].mean() + 0.25 * values[~main].mean()
                    error = float(abs(expected - uniform))
                    assert error < 1e-12
                    checks.append(error)
            loss = objective(values, main) + 1e-7 * gate.weight.square().sum()
            assert torch.isfinite(loss)
            loss.backward()
            assert torch.isfinite(gate.weight.grad).all()
            if iteration in (0, 19, 39, 59, 79):
                trace.append(float(loss.detach()))
            opt.step()
        return gate.weight.detach().clone(), trace

    return learn


def report():
    source = fit.t.path("5049-gate-fit.json")
    assert fit.t.sha(source) == LOCK
    old = json.loads(source.read_text())
    main = torch.tensor([k.endswith("/all") for k in old["keys"]])
    slope = slope_check(main)
    checks = []
    with patch.object(fit, "learn", train_folds(main, checks)):
        doc = fit.report(fit.t.ROOT)
    assert doc["keys"] == old["keys"] and doc["checks"] == old["checks"]
    for arm, result in doc["results"].items():

        def worst(d, arm=arm):
            raw = np.array(d["scores"][arm]["internal"]["means"])
            return float(max(0, -raw[~main.numpy()].min()))

        before, after = worst(old), worst(doc)
        result.update(
            priorGain=old["results"][arm]["gain"],
            priorWorst=before,
            worst=after,
            halved=after <= before / 2,
        )
    doc.update(
        run=5052,
        registration=REG,
        source=LOCK,
        temperature=TAU,
        uniformError=max(checks),
        gradientError=slope,
        checksRun=len(checks),
    )
    return doc


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(4)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
