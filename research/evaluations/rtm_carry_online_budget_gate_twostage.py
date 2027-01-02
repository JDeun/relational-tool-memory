"""R5180. Test whether early and refreshed revisions can share one table across trials."""

import argparse
import json
import sys
from pathlib import Path

import rtm_carry_online_budget_gate_clockbound as bound
import rtm_carry_online_budget_gate_reinforcement as prior
import torch

REG = "261a09bf2dd73af8a526478d140c977ac150006a"
LOCK = "a6f6ca8e853e166de13a57ef04c57fe5def629d3b71a1b40551a3bb318da88bf"
cross = prior.cross
basis = cross.basis
capacity = bound.capacity
pooled = bound.pooled
MID = (torch.arange(216) // 9 % 12) // 4 == 1


def signals(panels, a, mode, product):
    diff = cross.read(panels, list(range(len(panels))), a, mode)
    if not product:
        return diff
    m = basis.MODES.index(mode)
    out = []
    for (state, signal), (_, ix, read, *_) in zip(diff, panels, strict=True):
        initial = read[a, :, m, ix[:, 0]].transpose(0, 1)
        out.append(
            (
                state,
                torch.where((state // 4 == 2)[:, None, None], initial * signal, signal),
            )
        )
    return out


def freeze(part):
    state, q, group, b, c = part
    r, key = group.T
    keep = (state[r] % 12) // 4 != 1
    gain = b[~keep, 4] - c[~keep, 4, 4]
    fixed = b.new_zeros(24).index_add_(0, key[~keep], gain)
    return (state, q, group[keep], b[keep], c[keep]), fixed


def solve(parts, target, hold_middle):
    groups = [parts[j : j + 4] for j in (0, 4, 8)]
    if hold_middle:
        pieces, offset = zip(*(freeze(p) for p in parts), strict=True)
        fixed = torch.stack(offset).reshape(3, 4, 24).mean(1).flatten()
    else:
        pieces = parts
        fixed = torch.zeros_like(target)
    clean = [pieces[j : j + 4] for j in (0, 4, 8)]
    data = [
        torch.cat(v).numpy()
        for v in zip(*(cross.support.aggregate(g) for g in clean), strict=True)
    ]
    if hold_middle:
        assert all(not x[:, MID.numpy()].any() for x in data)
    test = capacity.solve(*data, (target - fixed).numpy(), iterations=128)
    if test["status"] != "unresolved":
        err = pooled.verify(test, clean, target - fixed, 24)
        assert err < 1e-12
        test["rowError"] = err
    if test["status"] == "feasible":
        x = pooled.witness.point(test["point"], 24, 9)
        if hold_middle:
            x.view(216, 5)[MID] = x.new_tensor([0, 0, 0, 0, 1])
        gains = torch.cat([pooled.witness.evaluate(g, x) for g in groups])
        assert float((gains - target).min()) > pooled.witness.LIMIT
        assert abs(float((gains - target).min()) - test["lower"]) < 1e-12
        test["fullScores"] = gains.tolist()
    return test


def report(folder):
    path = basis.t.path("5177-gate-reinforcement.json")
    assert basis.t.sha(path) == LOCK
    ref = json.loads(path.read_text())
    meta, panels, expanded = cross.load(folder)
    target = torch.cat(
        [pooled.witness.targets(panels[j : j + 4], meta["keys"]) for j in (0, 4, 8)]
    )
    results = {}
    for a, arm in enumerate(cross.ARMS):
        for mode in bound.ternary.MODES:
            key = f"{arm}/{mode}"
            src = bound.rotation.unique(a, mode)
            if src != a:
                for first, second in zip(
                    signals(panels, a, mode, True),
                    signals(panels, src, mode, True),
                    strict=True,
                ):
                    assert torch.equal(first[1], second[1])
                results[key] = {"sameAs": f"{cross.ARMS[src]}/{mode}"}
                continue
            results[key] = {}
            for product in (True, False):
                reads = signals(panels, a, mode, product)
                cuts = pooled.calibration(reads)
                parts = [
                    cross.support.cells(x, y, cuts)
                    for x, y in zip(expanded, reads, strict=True)
                ]
                for middle in [True, False] if product else [True]:
                    name = ("product" if middle else "all") if product else "difference"
                    test = solve(parts, target, middle)
                    results[key][name] = {
                        "cuts": cuts.tolist(),
                        "fixedMiddle": middle,
                        "test": test,
                    }
                    print(
                        key,
                        name,
                        test["status"],
                        len(test["traceMicro"]),
                        file=sys.stderr,
                        flush=True,
                    )
            assert not (
                results[key]["product"]["test"]["status"] == "feasible"
                and results[key]["all"]["test"]["status"] == "infeasible"
            )
    return {
        "run": 5180,
        "registration": REG,
        "source": LOCK,
        "keys": ref["keys"],
        "scipy": capacity.scipy.__version__,
        "targets": target.tolist(),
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
