"""Three paired interventions: quantity units, initial RTM, deferred write."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "879c8bbe40062d39ae2a669a4af6ef49baacf4d6"
ROOT = io.ROOT / "rtm-dory2-cube-879c8bbe4"
ARMS = (7, 18, 4, 15, 6, 17, 5, 16)
META = {
    "registration": REG,
    "arms": list(ARMS),
    "bits": ["normalize", "initial", "defer"],
    "columns": [
        *(f"c{i}" for i in range(8)),
        "allThreeNeighbors",
        "unique",
        "vsNormalized",
        "vsRaw",
    ],
}


def decompose(v):
    if len(v) != 8 or any(type(x) is not int or x not in (0, 1) for x in v):
        raise ValueError("Expected eight binary indicators")
    coefficients = [
        sum((-1) ** ((s ^ k).bit_count()) * v[k] for k in range(8) if k & s == k)
        for s in range(8)
    ]
    direction = 2 * v[7] - 1
    near = direction if all(v[k] != v[7] for k in (3, 5, 6)) else 0
    unique = direction if all(v[k] != v[7] for k in range(7)) else 0
    return (*coefficients, near, unique, sum(coefficients[2:]), sum(coefficients[1::2]))


def capture(folder):
    items = list(product((0, 1), repeat=8))
    io.save(
        folder / "cube.json",
        META,
        {
            "answers": np.asarray(items, np.int8),
            "effects": np.asarray(list(map(decompose, items)), np.int8),
        },
    )


def _checked(v):
    from rtm_repair_memodaydory_cubecheck import verify

    effects = decompose(v)
    if tuple(verify(v)) != effects or any(
        sum(effects[k] for k in range(8) if (k | s) == s) != v[s] for s in range(8)
    ):
        raise ArithmeticError("Integer differences failed to reconstruct the input")
    return effects


def summarize(answers):
    if (
        answers.ndim != 2
        or answers.dtype != np.bool_
        or answers.shape[1] != 8
        or not len(answers)
    ):
        raise ValueError("Expect at least one row of eight paired answers")
    z = np.asarray([_checked(v) for v in answers.astype(int).tolist()], np.int64)
    counts = answers.sum(0).tolist()
    totals = z.sum(0).tolist()
    if (
        totals[10] != counts[7] - counts[1]
        or totals[11] != counts[7] - counts[6]
        or np.any((z[:, 9] != 0) & (z[:, 8] != z[:, 9]))
    ):
        raise ArithmeticError("Inconsistent totals or neighbor effects")

    def signs(col):
        return [int((col > 0).sum()), int((col == 0).sum()), int((col < 0).sum())]

    return {
        "rows": len(z),
        "hits": counts,
        "coefficientSums": totals[:8],
        "interactionSigns": signs(z[:, 7]),
        "neighborSigns": signs(z[:, 8]),
        "uniqueSigns": signs(z[:, 9]),
        "vsNormalized": signs(z[:, 10]),
        "vsRaw": signs(z[:, 11]),
    }


def grid(folder, seal):
    path = folder / "cube.json"
    data = io.load(path, seal)
    info = json.loads(path.read_text())
    if {k: v for k, v in info.items() if k != "raw"} != META or set(data) != {
        "answers",
        "effects",
    }:
        raise ValueError("Unknown synthetic grid")
    a, z = data["answers"], data["effects"]
    if (
        a.shape != (256, 8)
        or z.shape != (256, 12)
        or a.dtype != np.int8
        or z.dtype != np.int8
        or not np.array_equal(a, list(product((0, 1), repeat=8)))
    ):
        raise ValueError("Missing, reordered or malformed answer patterns")
    for v, saved in zip(a.tolist(), z.tolist(), strict=True):
        if _checked(v) != tuple(saved):
            raise ValueError("Changed synthetic effects")
    return {
        "registration": REG,
        "seal": seal,
        "verified": True,
        "nonzeroWithoutNeighbor": int(((z[:, 7] != 0) & (z[:, 8] == 0)).sum()),
        "zeroWithNeighbor": int(((z[:, 7] == 0) & (z[:, 8] != 0)).sum()),
        "summary": summarize(a.astype(bool)),
    }


def panel(ok, numeric, conflict):
    if (
        ok.shape != (22, 8, 4, 2)
        or ok.dtype != np.bool_
        or any(
            m.shape != (8, 4) or m.dtype != np.bool_ or m.sum() != 16
            for m in (numeric, conflict)
        )
    ):
        raise ValueError("Expected complete paired responses and balanced splits")
    answers = ok[list(ARMS)].transpose(1, 2, 3, 0)
    groups = {
        "all": np.ones_like(conflict),
        "numeric": numeric,
        "other": ~numeric,
        "conflict": conflict,
        "invariant": ~conflict,
    }
    parts = {k: summarize(answers[m].reshape(-1, 8)) for k, m in groups.items()}
    for left, right in (("numeric", "other"), ("conflict", "invariant")):
        for key, values in parts["all"].items():
            if not np.array_equal(np.add(parts[left][key], parts[right][key]), values):
                raise ArithmeticError("Invalid split reconstruction")
    return parts


def physical(folder, seal, grid_seal):
    saved, check, detail = [
        json.loads((folder / name).read_text())
        for name in ("scores.json", "check.json", "detail.json")
    ]
    if (
        check.get("seal") != seal
        or detail.get("seal") != seal
        or check.get("reproduced") is not True
        or any(check.get(k) != v for k, v in saved.items())
    ):
        raise ValueError("Complete primary checks first")
    if grid(ROOT, grid_seal) != json.loads((ROOT / "grid.json").read_text()):
        raise ValueError("Synthetic audit not verified")
    from rtm_repair_memodaydory_unit_score import report

    if (
        json.loads(json.dumps(report("detail", folder, seal), allow_nan=False))
        != detail
    ):
        raise ValueError("Unverified detail")
    from rtm_repair_memodaydory_mistake_prepare import targets
    from rtm_repair_memodaydory_unit_prepare import TEST

    raw = io.load(folder / "unit.json", seal)
    y, c, _ = targets(TEST)
    groups = panel((raw["scores"] > 0) == y, raw["numeric"], c)
    for j, arm in enumerate(ARMS):
        if (
            groups["all"]["hits"][j] != saved["hits"][arm]
            or [groups[k]["hits"][j] for k in ("numeric", "other")]
            != check["quantities"]["hits"][arm]
            or [groups[k]["hits"][j] for k in ("conflict", "invariant")]
            != saved["byType"][arm]
        ):
            raise ArithmeticError("Verified primary counts do not match")
    return {
        "registration": REG,
        "seal": seal,
        "gridSeal": grid_seal,
        "verified": True,
        "arms": list(ARMS),
        "signOrder": ["positive", "zero", "negative"],
        "groups": groups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("capture", "grid", "physical"):
        p = sub.add_parser(name)
        p.add_argument("folder", type=Path)
        if name != "capture":
            p.add_argument("digest")
        if name == "physical":
            p.add_argument("grid_digest")
    a = parser.parse_args()
    if a.command == "capture":
        capture(a.folder)
    else:
        out = (
            grid(a.folder, a.digest)
            if a.command == "grid"
            else physical(a.folder, a.digest, a.grid_digest)
        )
        print(json.dumps(out, sort_keys=True, allow_nan=False))
