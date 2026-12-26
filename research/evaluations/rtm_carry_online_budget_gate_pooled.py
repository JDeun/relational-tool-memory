"""R5157. One weak-signal calibration and one table across three archives."""

import json
import sys

import numpy as np
import rtm_carry_online_budget_gate_capacity as capacity
import rtm_carry_online_budget_gate_ternary as ternary
import rtm_carry_online_budget_gate_witness as witness
import torch

REG = "ac5162987b688f0eda0d82ab78744b18aa24d326"
LOCK = "7d3d98abd6cef83d097052cb31fb7799ebb1cf177c3a523b8294a611cbd1f32b"
basis = ternary.basis


def calibration(reads):
    points = []
    for phase in range(3):
        z = torch.cat([signal[state // 4 == phase].abs() for state, signal in reads])
        k = (len(z) + 2) // 3
        x = z.kthvalue(k, dim=0).values
        assert ((z <= x).sum(0) >= k).all() and ((z < x).sum(0) < k).all()
        points.append(x)
    return torch.stack(points)


def verify(result, parts, target, states=12):
    if result["status"] == "feasible":
        x = witness.point(result["point"], states, 9)
        value = float(
            (torch.cat([witness.evaluate(p, x) for p in parts]) - target).min()
        )
        assert value > witness.LIMIT
        return abs(value - result["lower"])
    assert result["status"] == "infeasible"
    linear = torch.zeros((states, 9, 5), dtype=torch.float64)
    total = mass = 0.0
    for row in result["proof"]:
        weight = row["weight"]
        i, j = divmod(row["row"], 24)
        assert weight > 0 and i in (0, 1, 2)
        x = witness.point(row["point"], states, 9).requires_grad_()
        gap = witness.evaluate(parts[i], x, j)[j] - target[row["row"]]
        gradient = torch.autograd.grad(gap, x)[0]
        total += weight * float(gap.detach() - (gradient * x.detach()).sum())
        linear += weight * gradient
        mass += weight
    assert abs(mass - 1) < 1e-10
    value = (total + float(linear.amax(-1).clamp_min(0).sum())) / mass + result[
        "correction"
    ]
    assert value < -witness.LIMIT
    return abs(value - result["upper"])


def report():
    assert basis.t.sha(basis.t.path("5156-gate-ternaryfit.json")) == LOCK
    meta, panels = ternary.load()
    target = [witness.targets(panels[j : j + 4], meta["keys"]) for j in (0, 4, 8)]
    results = {}
    for a, arm in enumerate(basis.ARMS):
        for mode in ternary.MODES:
            name = f"{arm}/{mode}"
            reads = ternary.signals(panels, a, mode)
            cuts = calibration(reads)
            groups = []
            pairs = []
            tests = {}
            for h, series in enumerate(meta["series"]):
                parts = [
                    ternary.observations(panels[i], reads[i], cuts)
                    for i in range(4 * h, 4 * h + 4)
                ]
                groups.append(parts)
                pair = [
                    torch.stack(v).mean(0).numpy()
                    for v in zip(*map(ternary.compress, parts), strict=True)
                ]
                pairs.append(pair)
                result = capacity.solve(*pair, target[h].numpy(), iterations=128)
                if result["status"] != "unresolved":
                    result["rowError"] = witness.verify(result, parts, target[h])[
                        "error"
                    ]
                    assert result["rowError"] < 1e-12
                tests[f"R{series}"] = result
            data = [np.concatenate(v) for v in zip(*pairs, strict=True)]
            threshold = torch.cat(target)
            result = capacity.solve(*data, threshold.numpy(), iterations=128)
            if result["status"] != "unresolved":
                result["rowError"] = verify(result, groups, threshold)
                assert result["rowError"] < 1e-12
            tests["pooled"] = result
            labels = [v["status"] for v in tests.values()]
            assert not (labels[-1] == "feasible" and "infeasible" in labels[:3])
            results[name] = {"thresholds": cuts.tolist(), "tests": tests}
            print(name, labels, len(result["traceMicro"]), file=sys.stderr, flush=True)
    return {
        "run": 5157,
        "registration": REG,
        "source": LOCK,
        "scipy": capacity.scipy.__version__,
        "keys": [f"R{i}/{k}" for i in meta["series"] for k in meta["keys"]],
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
