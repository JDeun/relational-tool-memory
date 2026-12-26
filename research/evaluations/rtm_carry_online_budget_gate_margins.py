"""R5167. Maximize a smooth minimum of per-condition gains on two training trials."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_clockswap as swap
import rtm_carry_online_budget_gate_witness as witness
import torch

REG = "ded98c53c19b0e225060342caeba9561e9f5d262"
clockfit = swap.clockfit
basis = clockfit.basis
fit = clockfit.fit
TOL = fit.previous.TOL


def learn(data, main, gate_type, penalty):
    assert len(data) == 8 and gate_type is swap.GATE
    b, c = [
        torch.stack(v).reshape(2, 4, *v[0].shape).mean(1).flatten(0, 1)
        for v in zip(*data, strict=True)
    ]
    fixed = (b - c.diagonal(dim1=-2, dim2=-1)).sum(1)[:, -2:]
    mask = main.repeat(2)
    target = torch.where(mask, fixed.amax(1) + TOL, -TOL)
    assert mask.sum() == 8 and (~mask).sum() == 40
    gate = gate_type(b.new_zeros(3, 2))
    init = gate.logits.detach().clone()
    opt = torch.optim.Adam(gate.parameters(), lr=0.05)
    trace = []
    for j in range(120):
        opt.zero_grad(set_to_none=True)
        deficit = target - fit.score(b, c, gate.logits)
        tau = 2e-5 * 10 ** (-j / 119)
        obj = tau * (torch.logsumexp(deficit / tau, 0) - math.log(len(target)))
        loss = obj + 1e-8 * (gate.logits - init).square().sum() + penalty(gate.logits)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(gate.logits.grad).all()
        if j in (0, 39, 79, 119):
            trace.append([j, tau, float(loss.detach()), float(deficit.detach().max())])
        opt.step()
    return gate.logits.detach().clone(), trace, b, c, target


def trial(panels, expanded, meta, main, prev, frozen, i, arm):
    checks = []
    old = prev["results"][arm]

    def trainer(data, mask, cls, penalty, mode, train):
        assert len(set(train)) == 8
        trials = sorted({j // 4 for j in train})
        assert len(trials) == 2 and train == [
            4 * t + k for t in trials for k in range(4)
        ]
        new, trace, b, c, target = learn(data, mask, cls, penalty)
        # Reference checks use training rows only and run after training.
        other = torch.cat(
            [witness.targets(panels[4 * t : 4 * t + 4], meta["keys"]) for t in trials]
        )
        gap = float((target - other).abs().max())
        assert gap < 1e-12
        held = next(n for n in range(3) if n not in trials)
        record = old["weights"][mode][held]
        assert record["train"] == train and not set(train).intersection(record["held"])
        earlier = b.new_tensor(record["logits"])
        deficits = [target - fit.score(b, c, x) for x in (earlier, new)]
        checks.append(
            {
                "mode": mode,
                "held": held,
                "targetError": gap,
                "previousMax": float(deficits[0].max()),
                "currentMax": float(deficits[1].max()),
                "deficits": [v.tolist() for v in deficits],
            }
        )
        return new, trace

    r = fit.evaluate(
        expanded,
        i,
        arm,
        main,
        prev,
        frozen,
        swap.GATE,
        clockfit.elapsed.coupled.penalty,
        unsplit=panels,
        trainer=trainer,
    )
    assert len(checks) == 18 and r["checked"] == 72 and max(r["checks"]) < 1e-12
    for mode in basis.MODES[:6]:
        for w, v in zip(r["weights"][mode], old["weights"][mode], strict=True):
            assert all(w[k] == v[k] for k in ("cuts", "train", "held"))
    train = [t for t in checks if t["mode"] == "internal"]
    assert sorted(t["held"] for t in train) == [0, 1, 2]
    r["training"] = checks
    r["averageDeficit"] = [
        sum(t[k] for t in train) / 3 for k in ("previousMax", "currentMax")
    ]
    r["improvesTrain"] = r["averageDeficit"][1] < r["averageDeficit"][0] - TOL
    r["improvesGuards"] = (
        r["losses"]["internal"] < old["losses"]["internal"]
        and r["worst"]["internal"] < old["worst"]["internal"] - TOL
    )
    return r


def report(folder):
    p = basis.t.path("5163-gate-clockfit.json")
    source = basis.t.path("5162-gate-elapsed.json")
    calibration = basis.t.path("5155-gate-ternary.json")
    assert basis.t.sha(p) == swap.LOCK and basis.t.sha(source) == clockfit.LOCK
    assert basis.t.sha(calibration) == fit.LOCK
    prev, ref, frozen = [json.loads(f.read_text()) for f in (p, source, calibration)]
    meta, panels = fit.ternary.load()
    assert (
        prev["keys"]
        == ref["keys"]
        == [f"R{n}/{k}" for n in meta["series"] for k in meta["keys"]]
    )
    expanded = clockfit.expand(folder, ref["checks"], panels)
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    results = {
        arm: trial(panels, expanded, meta, main, prev, frozen, i, arm)
        for i, arm in enumerate(basis.ARMS)
    }
    for mode in ("direct", "relationOff", "mlp", "untied", "fixed", "odds"):
        np.testing.assert_array_equal(
            results["Qwen4388"]["panels"][mode], results["Gemma4388"]["panels"][mode]
        )
    return {
        "run": 5167,
        "registration": REG,
        "source": swap.LOCK,
        "keys": ref["keys"],
        "controls": fit.previous.CONTROLS,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder), sort_keys=True, allow_nan=False))
