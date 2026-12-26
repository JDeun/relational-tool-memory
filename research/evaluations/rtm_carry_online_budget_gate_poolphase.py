"""R5176. Pool separate validation evidence by observation phase."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_splitselect as split
import torch

REG = "f1cefb532df78d150fb3ba28f4ae1df22f3e11a4"
LOCK = "d6746ee783d515a8d7836002b7f6422247de4930dbcc6dc8cc0787fcd6cef08a"
prev = split.prev
cross = prev.cross
basis = cross.basis
NAMES = ("phase", "state", "global", "separate", "detail", "parent")
CELL = torch.arange(216)
PHASE = (CELL // 9 % 12) // 4
GROUPS = {"phase": PHASE, "state": CELL // 9, "global": CELL * 0, "separate": CELL}


def tables(record):
    return [
        prev.table(torch.tensor(x), torch.tensor(y, dtype=torch.float64))
        for x, y in (record["weights"][key] for key in ("parent", "detail"))
    ]


def delta(b, c, base, detail):
    return (
        cross.support.difference(b, c, detail)[0]
        - cross.support.difference(b, c, base)[0]
    )


def choose(record, validation, main):
    parent, detail = tables(record)
    evidence = torch.stack(
        [delta(b, c, parent, detail)[main].mean(0) for b, c in validation]
    )
    masks = {}
    summary = {}
    for name, idx in GROUPS.items():
        pooled = evidence.new_zeros(2, int(idx.max()) + 1).index_add_(1, idx, evidence)
        chosen = (pooled > prev.TOL).all(0)
        masks[name] = chosen[idx]
        if name != "separate":
            summary[name] = pooled.tolist()
    assert masks["separate"].nonzero().flatten().tolist() == record["separate"]
    masks.update(detail=CELL >= 0, parent=CELL < 0)
    return parent, detail, masks, summary


def unmerged(panel, z):
    # Each row picks one cell for each of the five archived reads.
    state, q, group, b, c = panel
    r, key = group.T
    idx = 9 * state[r, None] + q.argmax(-1)[r]
    x = z[idx]
    score = ((b[:, None] - (x @ c)) * x).sum(-1) / idx.shape[1]
    return (
        b.new_zeros(24, 216)
        .view(-1)
        .index_add_(0, (key[:, None] * 216 + idx).flatten(), score.flatten())
        .view(24, 216)
    )


def evaluate(plan, held, compact, item, main):
    parent, detail, masks, summary = plan
    base, fine = [torch.stack([unmerged(p, z) for p in held]) for z in (parent, detail)]
    b, c = compact
    scores = {}
    errors = []
    for name, mask in masks.items():
        raw = torch.where(mask, fine, base).sum(-1)
        z = torch.where(mask[:, None], detail, parent)
        value = ((b - (c @ z[..., None]).squeeze(-1)) * z).sum((-1, -2))
        errors.append(float((value - raw.mean(0)).abs().max()))
        if name in item["scores"]:
            old = raw.new_tensor(item["scores"][name])
            errors.append(float((old - raw).abs().max()))
            raw = old
        scores[name] = raw
    gains = (fine - base)[:, main].mean((0, 1))
    by_phase = gains.new_zeros(3).index_add_(0, PHASE, gains)
    decision = masks["phase"].view(2, 3, 36)[0, :, 0]
    assert torch.equal(decision[PHASE], masks["phase"])
    changes = by_phase * decision
    errors.append(
        abs(float((scores["phase"] - scores["parent"])[:, main].mean() - changes.sum()))
    )
    assert max(errors) < 1e-12
    return scores, {
        "validation": summary,
        "accepted": decision.tolist(),
        "available": by_phase.tolist(),
        "contribution": changes.tolist(),
        "error": max(errors),
        "scores": {k: v.tolist() for k, v in scores.items()},
    }


def policy(panels, expanded, a, mode, reference, data, i, main, bank):
    source = "internal" if mode == "off" else mode
    train, valid, test = cross.split(*divmod(i, 2))
    assert data[mode][i]["test"] == test
    cuts = torch.tensor(reference[source][i]["cuts"], dtype=torch.float64)
    if mode == "off":
        plans = bank[i]
    else:
        plans = []
        for j, record in enumerate(data[mode][i]["turns"]):
            approval = [g[1 - j] for g in valid]
            assert record["approval"] == approval and record["calibration"] == [
                g[j] for g in valid
            ]
            assert set(approval).isdisjoint(
                test + record["calibration"] + [h for g in train for h in g]
            )
            validation = [
                cross.support.aggregate([p])
                for p in cross.rows(panels, expanded, approval, a, mode, cuts)
            ]
            plans.append(choose(record, validation, main))
        if mode == "internal":
            bank[i] = plans
    held = cross.rows(panels, expanded, test, a, mode, cuts)
    compact = cross.support.aggregate(held)
    turns = [
        evaluate(plan, held, compact, item, main)
        for plan, item in zip(plans, data[mode][i]["turns"], strict=True)
    ]
    return {
        "test": test,
        "turns": [r for _, r in turns],
        "scores": {
            key: torch.stack([s[key] for s, _ in turns]).mean(0).tolist()
            for key in NAMES
        },
    }


@torch.no_grad()
def report(folder):
    path = basis.t.path("5173-gate-splitselect.json")
    src = basis.t.path("5170-gate-crossfit.json")
    assert basis.t.sha(path) == LOCK and basis.t.sha(src) == split.fraction.runtime.LOCK
    doc = json.loads(path.read_text())
    ref = json.loads(src.read_text())
    assert doc["registration"] == split.REG and doc["keys"] == ref["keys"]
    meta, panels, expanded = cross.load(folder)
    main = np.array([k.endswith("/all") for k in meta["keys"]])
    results = {}
    for a, arm in enumerate(cross.ARMS):
        records = {}
        bank = {}
        old = doc["results"][arm]
        for mode in cross.MODES:
            records[mode] = [
                policy(
                    panels,
                    expanded,
                    a,
                    mode,
                    ref["results"][arm]["records"],
                    old["records"],
                    i,
                    torch.from_numpy(main),
                    bank,
                )
                for i in range(6)
            ]
            print(arm, mode, file=sys.stderr, flush=True)
        stats = split.fraction.summarize(
            records, old["separate"], np.tile(main, 3), NAMES
        )
        for key in ("detail", "separate", "parent"):
            for mode in cross.MODES:
                np.testing.assert_array_equal(
                    stats[key]["means"][mode], old[key]["means"][mode]
                )
        results[arm] = {"records": records, **stats}
    return {
        "run": 5176,
        "registration": REG,
        "source": LOCK,
        "splits": split.fraction.runtime.LOCK,
        "keys": doc["keys"],
        "controls": cross.fit.previous.CONTROLS,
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
