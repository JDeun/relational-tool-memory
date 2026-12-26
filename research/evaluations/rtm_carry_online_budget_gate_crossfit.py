"""R5170. Fit a policy, validate its use on separate repeats, test on a third trial."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_support as support
import rtm_carry_online_budget_gate_transferfit as transfer
import torch

REG = "080f6a653e1d65cbbe381c7a7dd0b839d6fe7a94"
LOCK = "83586a887bde6f6dcd50890f68727b89fc6d9bb74a3257b13680800d4ffa714d"
basis = transfer.basis
fit = transfer.fit
pooled = transfer.bound.pooled
witness = transfer.witness
ARMS = basis.ARMS
MODES = (*basis.MODES[:6], "off")
SPLITS = ("reuse", "separate")


def split(hold, side):
    assert hold in range(3) and side in (0, 1)
    trials = [t for t in range(3) if t != hold]
    train = [[4 * t + 2 * side + i for i in range(2)] for t in trials]
    valid = [[4 * t + 2 * (1 - side) + i for i in range(2)] for t in trials]
    test = list(range(4 * hold, 4 * hold + 4))
    assert sorted([i for block in train + valid for i in block] + test) == list(
        range(12)
    )
    return train, valid, test


def load(folder):
    p = basis.t.path("5169-gate-support.json")
    a = basis.t.path("5162-gate-elapsed.json")
    assert basis.t.sha(p) == LOCK and basis.t.sha(a) == support.clockfit.LOCK
    meta, panels = fit.ternary.load()
    assert json.loads(p.read_text())["keys"] == [
        f"R{n}/{k}" for n in meta["series"] for k in meta["keys"]
    ]
    expanded = support.clockfit.expand(
        folder, json.loads(a.read_text())["checks"], panels
    )
    return meta, panels, expanded


def read(panels, indices, a, mode):
    name = "relationOff" if mode == "off" else mode
    return fit.ternary.signals([panels[i] for i in indices], a, name)


def rows(panels, expanded, indices, a, mode, cuts):
    signals = read(panels, indices, a, mode)
    return [
        support.cells(expanded[i], info, cuts)
        for i, info in zip(indices, signals, strict=True)
    ]


def optimize(parts, threshold, solutions, stored, cache):
    # Two panels per training trial. R5151's row audit divides by four.
    data = [support.aggregate(g) for g in parts]
    b, c = [torch.cat(x) for x in zip(*data, strict=True)]
    assert b.shape == (48, 216, 5)
    key = "-".join(map(basis.digest, (b, c, threshold)))
    if key not in solutions:
        path = cache / f"{key}.json" if cache else None
        if stored is not None:
            sol = stored[key]
        elif path and path.exists():
            sol = json.loads(path.read_text())
        else:
            sol = transfer.bound.capacity.solve(
                b.numpy(), c.numpy(), threshold.numpy(), iterations=128
            )
            if sol["status"] == "feasible":
                del sol["proof"]
            if path:
                with path.open("x") as f:
                    json.dump(sol, f, allow_nan=False)
        solutions[key] = sol
    sol = solutions[key]
    assert sol["lower"] is not None
    x = witness.point(sol["point"], 24, 9)
    z = transfer.probabilities(x).softmax(-1)[..., 1:]
    error = 0.0
    if sol["status"] != "unresolved":
        error = pooled.verify(sol, [g + g for g in parts], threshold, states=24)
    margin = fit.score(b, c, transfer.probabilities(x)) - threshold
    error = max(error, abs(float(margin.min()) - sol["lower"]))
    for j, part in enumerate(parts):
        raw = witness.evaluate(part, z) * 2
        error = max(
            error,
            float(
                (raw - threshold[24 * j : 24 * j + 24] - margin[24 * j : 24 * j + 24])
                .abs()
                .max()
            ),
        )
    assert error < 1e-12
    return key, z.reshape(216, 5), data, error


def evaluate(parts, z, masks):
    b, c = support.aggregate(parts)
    diff, base = support.difference(b, c, z)
    anchor = torch.zeros_like(z)
    anchor[:, 4] = 1
    scores = {}
    error = 0.0
    for name, mask in masks.items():
        weights = torch.where(mask[:, None], z, anchor)
        values = torch.stack(
            [4 * witness.evaluate([row], weights.reshape(24, 9, 5)) for row in parts]
        )
        check = base.sum(1) + diff[:, mask].sum(1)
        error = max(error, float((check - values.mean(0)).abs().max()))
        scores[name] = values
    assert error < 1e-12
    return scores, error


def policy(
    index,
    mode,
    hold,
    side,
    meta,
    panels,
    expanded,
    main,
    bank,
    solutions,
    stored,
    cache,
):
    train, valid, test = split(hold, side)
    if mode == "off":
        cuts, z, masks = bank[hold, side]
        rec = {"source": "internal"}
    else:
        cuts = pooled.calibration(
            read(panels, [i for block in train for i in block], index, mode)
        )
        parts = [rows(panels, expanded, g, index, mode, cuts) for g in train]
        threshold = torch.cat(
            [witness.targets([panels[i] for i in g + g], meta["keys"]) for g in train]
        )
        key, z, data, error = optimize(parts, threshold, solutions, stored, cache)
        validation = [
            support.aggregate(rows(panels, expanded, g, index, mode, cuts))
            for g in valid
        ]
        groups = {
            name: support.classify(v, main, z)[0]
            for name, v in zip(SPLITS, (data, validation), strict=True)
        }
        masks = {k: v == 3 for k, v in groups.items()}
        rec = {
            "solution": key,
            "cuts": cuts.tolist(),
            "groups": {k: v.tolist() for k, v in groups.items()},
            "trainingError": error,
        }
        if mode == "internal":
            bank[hold, side] = cuts, z, masks
    # First access to the held-out observations for this policy.
    held = rows(panels, expanded, test, index, mode, cuts)
    scores, err = evaluate(held, z, masks)
    rec.update(
        {
            "train": train,
            "validation": valid,
            "test": test,
            "evaluationError": err,
            "scores": {k: v.tolist() for k, v in scores.items()},
        }
    )
    return rec


def summarize(meta, records, panels):
    raw = {name: {} for name in SPLITS}
    for mode, group in records.items():
        for name in SPLITS:
            x = np.array([r["scores"][name] for r in group]).reshape(3, 2, 4, 24)
            raw[name][mode] = x.mean(1).reshape(12, 24)
    for h, mode in ((-2, "fixed"), (-1, "odds")):
        values = []
        for _, _, _, group, b, c in panels:
            gain = b[:, h] - c[:, h, h]
            values.append(b.new_zeros(24).index_add_(0, group[:, 1], gain).numpy())
        for name in SPLITS:
            raw[name][mode] = np.stack(values)
    mask = np.tile([k.endswith("/all") for k in meta["keys"]], 3)
    raw["separate"]["reuse"] = raw["reuse"]["internal"]
    return {name: fit.previous.summarize(d, mask) for name, d in raw.items()}


def report(folder, replay, cache):
    meta, panels, expanded = load(folder)
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    solutions = {}
    stored = json.loads(replay.read_text())["solutions"] if replay else None
    results = {}
    if cache:
        cache.mkdir(exist_ok=True)
    for i, arm in enumerate(ARMS):
        bank = {}
        records = {}
        for mode in MODES:
            records[mode] = [
                policy(
                    i,
                    mode,
                    h,
                    s,
                    meta,
                    panels,
                    expanded,
                    main,
                    bank,
                    solutions,
                    stored,
                    cache,
                )
                for h in range(3)
                for s in range(2)
            ]
            print(arm, mode, len(solutions), file=sys.stderr, flush=True)
        results[arm] = {"records": records, **summarize(meta, records, panels)}
    for s in SPLITS:
        for m in ("direct", "relationOff", "mlp", "untied", "fixed", "odds"):
            np.testing.assert_array_equal(
                results["Qwen4388"][s]["means"][m], results["Gemma4388"][s]["means"][m]
            )
    return {
        "run": 5170,
        "registration": REG,
        "source": LOCK,
        "scipy": transfer.bound.capacity.scipy.__version__,
        "keys": [f"R{n}/{k}" for n in meta["series"] for k in meta["keys"]],
        "solutions": solutions,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            report(args.folder, args.replay, args.cache),
            sort_keys=True,
            allow_nan=False,
        )
    )
