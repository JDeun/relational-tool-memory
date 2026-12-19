"""R5175. Require two approvals and compare with equally many random overrides."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_splitselect as split
import torch

REG = "fcf44c36debae583ee0e50c66cb50bb6ea1f7f2f"
LOCK = "d6746ee783d515a8d7836002b7f6422247de4930dbcc6dc8cc0787fcd6cef08a"
prev = split.prev
cross = prev.cross
basis = cross.basis
NAMES = ("both", "matchReuse", "matchSeparate", "separate", "reuse", "parent")


def decide(record, held, b, c, item):
    masks = torch.zeros((2, 216), dtype=torch.bool)
    for i, key in enumerate(("reuse", "separate")):
        masks[i, record[key]] = True
    keep = masks.all(0)
    k = int(keep.sum())
    parent, detail = [
        prev.table(torch.tensor(x), torch.tensor(y, dtype=b.dtype))
        for x, y in (record["weights"][key] for key in ("parent", "detail"))
    ]
    z = torch.where(keep[:, None], detail, parent)
    raw = torch.stack(
        [4 * cross.witness.evaluate([p], z.reshape(24, 9, 5)) for p in held]
    )
    compact = ((b - (c @ z[..., None]).squeeze(-1)) * z).sum((-1, -2))
    errors = [float((compact - raw.mean(0)).abs().max())]
    scores = {
        key: b.new_tensor(item["scores"][key])
        for key in ("parent", "reuse", "separate")
    }
    scores["both"] = raw
    # Uniform sampling without replacement includes each eligible state with
    # probability k/n. Check the expectation again from state contributions.
    delta = (
        cross.support.difference(b, c, detail)[0]
        - cross.support.difference(b, c, parent)[0]
    )
    for i, key in enumerate(("reuse", "separate")):
        n = int(masks[i].sum())
        ratio = k / max(n, 1)
        assert k <= n
        expected = scores["parent"] + ratio * (scores[key] - scores["parent"])
        check = scores["parent"].mean(0) + ratio * delta[:, masks[i]].sum(-1)
        errors.append(float((expected.mean(0) - check).abs().max()))
        scores[NAMES[i + 1]] = expected
    assert max(errors) < 1e-12
    return scores, {
        "eligible": masks.sum(-1).tolist(),
        "intersection": keep.nonzero().flatten().tolist(),
        "error": max(errors),
        "scores": {key: v.tolist() for key, v in scores.items()},
    }


def policy(panels, expanded, a, mode, reference, data, i):
    source = "internal" if mode == "off" else mode
    test = cross.split(*divmod(i, 2))[2]
    assert data[mode][i]["test"] == test
    cuts = torch.tensor(reference[source][i]["cuts"], dtype=torch.float64)
    held = cross.rows(panels, expanded, test, a, mode, cuts)
    b, c = cross.support.aggregate(held)
    turns = [
        decide(s, held, b, c, d)
        for s, d in zip(data[source][i]["turns"], data[mode][i]["turns"], strict=True)
    ]
    assert len(turns) == 2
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
                )
                for i in range(6)
            ]
            print(arm, mode, file=sys.stderr, flush=True)
        stats = split.fraction.summarize(
            records, old["separate"], np.tile(main, 3), NAMES
        )
        for key in ("reuse", "separate", "parent"):
            for mode in cross.MODES:
                np.testing.assert_array_equal(
                    stats[key]["means"][mode], old[key]["means"][mode]
                )
        results[arm] = {"records": records, **stats}
    return {
        "run": 5175,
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
