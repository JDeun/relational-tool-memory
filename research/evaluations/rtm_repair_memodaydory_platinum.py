"""PLATINUM. Evaluate fixed answer and routing policies on a separate latent law."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_alhena as a
import rtm_repair_memodaydory_tin as t

SEEDS = (1702101, 1702102, 1702103)
MODES = ("value", "route", "blind", "always", "keep", "independent", "own")
SITES = ("site0", "site2", "site4")
BASE = Q(39, 64)
FIELDS = ("read", "error", "R", "F", "fix", "lose", "changed", "hit", "net")


def validate(models):
    if tuple(m["seed"] for m in models) != SEEDS:
        raise ValueError("unexpected seeds")


def tuples(x):
    return tuple(map(tuples, x)) if isinstance(x, list) else x


def replay(model, law):
    rows = []
    for policy in model["trees"]:
        scores = law.replay(tuples(policy))
        row = tuple(int(x * law.scale) for x in scores)
        if any(n != q * law.scale for n, q in zip(row, scores, strict=True)):
            raise ArithmeticError("law denominator")
        rows.append(row)
    return rows


def cases(worlds):
    """History weights use 2 devices * 3 probe types * 2 horizons * 2 B * 2 H."""
    for i, h, b, quality in product(range(80), range(2), range(2), t.H):
        u, d = worlds[("fresh", "original")[i // 40]][("now", "next")[h]][i % 40]
        mass = u + d
        # 16 times conditional masses where B is wrong given N=0 and N=1.
        yield (
            i,
            h,
            b,
            quality,
            mass,
            mass * int(8 * (1 - quality)),
            16 * (d if b else u),
        )


def summary(total, scale, c):
    n, read, error, r, f, fix, lose = total
    if n <= 0:
        raise ArithmeticError("empty law")
    denominator = n * scale
    read, error, r, f, fix, lose = [
        Q(k, denominator) for k in (read, error, r, f, fix, lose)
    ]
    changed = fix + lose
    if not (0 <= changed <= read <= 1 and 0 <= error <= 1 and r + f <= 3):
        raise ArithmeticError("probability range")
    hit = BASE + fix - lose
    net = fix - lose - c * (r + 3 * f)
    return dict(
        zip(FIELDS, (read, error, r, f, fix, lose, changed, hit, net), strict=True)
    )


def add(total, mass, bad0, bad1, flip, counts, scale):
    zero, one, r, f = counts
    size = 16 * mass
    total[0] += size
    total[1] += size * (zero + one)
    total[2] += size * (zero + scale // 2 - one)
    total[3] += size * r
    total[4] += size * f
    if flip:
        fixed = zero * bad0 + one * bad1
        total[5] += fixed
        total[6] += size * (zero + one) - fixed


def evaluate(model, panels, law, c, keys=None, modes=MODES):
    keys = tuple(model["bits"] if keys is None else keys)
    counts = replay(model, law)
    totals = {mode: {k: [0] * 7 for k in keys} for mode in modes}
    for i, h, b, quality, mass, bad0, bad1 in panels:
        meta = model["lookup"][f"{quality}|{c}"]
        index = str((1 - 2 * b) * model["margin"][i][h])
        value, blind, independent = meta["lookup"][index]
        fixed = {
            "value": value,
            "blind": blind,
            "independent": independent,
            "route": meta["route"],
            "keep": model["keep"],
            "always": model["always"],
        }
        for mode, methods in totals.items():
            for key, z in methods.items():
                policy = meta["own"][key][i][h][b] if mode == "own" else fixed[mode]
                flip = model["bits"][key][i][h] != b
                add(z, mass, bad0, bad1, flip, counts[policy], law.scale)
    if any(z[0] != 16 * 48 * a.TOTAL for v in totals.values() for z in v.values()):
        raise ArithmeticError("incorrect sampling mass")
    return {
        mode: {k: summary(z, law.scale, c) for k, z in v.items()}
        for mode, v in totals.items()
    }


def average(i, j):
    if isinstance(i, dict):
        return {k: average(v, j[k]) for k, v in i.items()}
    return (i + j) / 2


def audit(model, panels):
    scores = {}
    laws = {"I": t.Law(copy=0), "C": t.Law(copy=1)}
    for c in t.C:
        parts = {k: evaluate(model, panels, law, c) for k, law in laws.items()}
        parts["mix"] = average(parts["I"], parts["C"])
        scores[str(c)] = parts
    same = {
        key: all(
            data[key] == data[key + "_exact"]
            for vals in scores.values()
            for cov in vals.values()
            for data in cov.values()
        )
        for key in SITES
    }
    return {"seed": model["seed"], "same": same, "scores": scores}


if __name__ == "__main__":
    models = json.loads(Path(sys.argv[1]).read_text())
    validate(models)
    rows = list(cases(a.laws()))
    print(
        json.dumps(
            [audit(model, rows) for model in models],
            sort_keys=True,
            default=float,
            allow_nan=False,
        )
    )
