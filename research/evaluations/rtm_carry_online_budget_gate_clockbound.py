"""R5166. Certify or refute common age-dependent trust policies on 72 constraints."""

import argparse
import json
import sys
from pathlib import Path

import rtm_carry_online_budget_gate_clockfit as clockfit
import rtm_carry_online_budget_gate_rotate as rotation
import torch

REG = "c9480ebef8695aed98ee97349ebff7415ee5fa7e"
pooled = rotation.pooled
basis = pooled.basis
ternary = pooled.ternary
capacity = pooled.capacity


def group(panel, expanded, info, cuts):
    single = ternary.observations(panel, info, cuts)
    state, q, _, _, _ = single
    common, _, _, idx, b, c = expanded
    full = clockfit.ElapsedPhaseTrust.state(common)
    assert torch.equal(full, torch.cat((state, state + 12)))
    dual = full, q.repeat(2, 1, 1), idx, b[:, 1:], c[:, 1:, 1:]
    pair = ternary.compress(dual, 24)
    errors = [
        float((x[:, :108] + x[:, 108:] - y).abs().max())
        for x, y in zip(pair, ternary.compress(single), strict=True)
    ]
    assert max(errors) < 1e-12
    return dual, pair, max(errors)


def solve(old, data, target):
    if old["status"] == "feasible":
        x = pooled.witness.point(old["point"], 12, 9).repeat(2, 1, 1).numpy().ravel()
        value = float(capacity.margin(*data, target.numpy(), x).min())
        assert value > pooled.witness.LIMIT and abs(value - old["lower"]) < 1e-12
        return {
            "status": "feasible",
            "point": capacity.sparse(x),
            "lower": value,
            "method": "copied",
            "traceMicro": [],
        }
    assert old["status"] == "infeasible"
    test = capacity.solve(*data, target.numpy(), iterations=128)
    test["method"] = "optimized"
    return test


def report(folder, replay=None):
    previous = basis.t.path("5157-gate-pooled.json")
    origin = basis.t.path("5162-gate-elapsed.json")
    assert (
        basis.t.sha(previous) == rotation.LOCK and basis.t.sha(origin) == clockfit.LOCK
    )
    parent = json.loads(previous.read_text())
    archive = json.loads(origin.read_text())
    meta, panels = ternary.load()
    expanded = clockfit.expand(folder, archive["checks"], panels)
    target = torch.cat(
        [pooled.witness.targets(panels[j : j + 4], meta["keys"]) for j in (0, 4, 8)]
    )
    assert (
        archive["keys"]
        == parent["keys"]
        == [f"R{n}/{k}" for n in meta["series"] for k in meta["keys"]]
    )
    ref = None if replay is None else json.loads(replay.read_text())["results"]
    results = {}
    for a, arm in enumerate(basis.ARMS):
        for mode in ternary.MODES:
            name = f"{arm}/{mode}"
            reads = ternary.signals(panels, a, mode)
            source = rotation.unique(a, mode)
            if source != a:
                base = ternary.signals(panels, source, mode)
                assert all(
                    torch.equal(x, y)
                    for l, r in zip(reads, base, strict=True)
                    for x, y in zip(l, r, strict=True)
                )
                results[name] = {"sameAs": f"{basis.ARMS[source]}/{mode}"}
                continue
            record = parent["results"][name]
            cuts = pooled.calibration(reads)
            assert cuts.tolist() == record["thresholds"]
            parts = []
            pairs = []
            errors = []
            for i in range(12):
                dual, pair, error = group(panels[i], expanded[i], reads[i], cuts)
                parts.append(dual)
                pairs.append(pair)
                errors.append(error)
            groups = [parts[j : j + 4] for j in (0, 4, 8)]
            data = [
                torch.stack(v).reshape(3, 4, *v[0].shape).mean(1).flatten(0, 1).numpy()
                for v in zip(*pairs, strict=True)
            ]
            old = record["tests"]["pooled"]
            if ref is None:
                test = solve(old, data, target)
            else:
                test = ref[name]["test"]
                if test["method"] == "optimized":
                    b, c = data
                    scale = capacity.SCALE
                    upper = (
                        capacity.verify(
                            b * scale,
                            (c + c.swapaxes(-1, -2)) * (0.5 * scale),
                            target.numpy() * scale,
                            test["proof"],
                            test["correction"] * scale,
                        )
                        / scale
                    )
                    assert abs(upper - test["upper"]) < 1e-12
                    x = pooled.witness.point(test["point"], 24, 9).numpy().ravel()
                    assert (
                        abs(
                            float(capacity.margin(*data, target.numpy(), x).min())
                            - test["lower"]
                        )
                        < 1e-12
                    )
                else:
                    assert {k: v for k, v in test.items() if k != "rowError"} == solve(
                        old, data, target
                    )
            if test["status"] != "unresolved":
                test["rowError"] = pooled.verify(test, groups, target, states=24)
                assert test["rowError"] < 1e-12
            results[name] = {
                "before": old["status"],
                "mergeError": max(errors),
                "test": test,
            }
            print(
                name,
                test["method"],
                test["status"],
                len(test["traceMicro"]),
                file=sys.stderr,
                flush=True,
            )
    assert len([v for v in results.values() if "test" in v]) == 8
    return {
        "run": 5166,
        "registration": REG,
        "source": rotation.LOCK,
        "elapsed": clockfit.LOCK,
        "scipy": capacity.scipy.__version__,
        "keys": parent["keys"],
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder, args.replay), sort_keys=True, allow_nan=False))
