"""CORONA. Test reliability corrections on training and untrained switch rates."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path
from statistics import mean

import rtm_repair_memodaydory_penumbra as p
import rtm_repair_memodaydory_regulus as r
import torch
from rtm_repair_memodaydory_penumbra import a, n, z

NEW = tuple(Q(i, 8) for i in (1, 3, 5, 7))


def masses(rates):
    out = {h: [] for h in rates}
    for t, states, _, _ in n.prefixes((*z.RATES, *NEW), 8):
        if t == 8:
            for h in rates:
                out[h].append(states[h])
    return out


def average(group):
    return list(map(n.posterior, p.aggregate(group.values())))


def shifts(values, last, law):
    total = sum(map(sum, law))
    kept = softer = flat = 0
    for b, x, ud in zip(values, last, law, strict=True):
        kept += sum(ud) * ((b >= n.HALF) == (x >= n.HALF))
        delta = abs(b - n.HALF) - abs(x - n.HALF)
        softer += sum(ud) * (float(delta) < -1e-9)
        flat += sum(ud) * (abs(float(delta)) <= 1e-9)
    return {
        "keep": kept / total,
        "reverse": (total - kept) / total,
        "weaker": softer / total,
        "same_confidence": flat / total,
    }


def leave(rows, rates):
    ans = []
    for drop in (None, *rates):
        active = [row for row in rows if row["h"] != str(drop)]

        def value(k, key, active=active):
            return mean(row[key] for row in active if row["method"] == k)

        for key in ("H", "net", "accuracy", "brier"):
            detail = {
                k: value(k, key) for k in sorted({row["method"] for row in active})
            }
            pick = min if key == "brier" else max

            def best(keys, pick=pick, detail=detail):
                m = pick(detail[k] for k in keys)
                return sorted(k for k in keys if abs(detail[k] - m) <= 1e-12)

            ans.append(
                {
                    "drop": str(drop) if drop is not None else None,
                    "metric": key,
                    "trained": best(r.DIMS),
                    "shared": best([*r.DIMS, "latest", "exact", "six"]),
                    "scores": detail,
                }
            )
    return ans


def beliefs(model, cuts):
    x = r.u.bits()
    ctx = r.context(model["seed"], x)
    result = {"latest": [Q(49, 86) if i % 2 else Q(1, 14) for i in range(256)]}
    for k, v in model["weights"].items():
        t = torch.tensor(v, dtype=r.u.DT)
        delta = r.correction(ctx, t, k)
        result[k] = p.decode((ctx.odds + delta).sigmoid())
        if k in r.PLACE:
            result["reverse_" + k] = p.decode((ctx.odds - delta).sigmoid())
        if k == "matrix":
            internal = (ctx.odds + delta).sigmoid()
            exact = (ctx.odds + r.correction(ctx, t, "exact")).sigmoid()
            result["exact"] = p.decode(exact)
            test = p.compare(internal, exact, cuts)
    return result, test


def run(model, book, cuts, old, new):
    vals, test = beliefs(model, cuts)
    vals["six"] = average(old)
    out = {"seed": model["seed"], "exact": test}
    for kind, worlds in (("train", old), ("heldout", new)):
        rows = []
        include = {"four": average(new)} if kind == "heldout" else {}
        for h, law in worlds.items():
            for method, q in {
                **vals,
                **include,
                "known": list(map(n.posterior, law)),
            }.items():
                rows.append(
                    {
                        "method": method,
                        "h": str(h),
                        **p.report(book, q, law),
                        **shifts(q, vals["latest"], law),
                    }
                )
        out[kind] = {"rows": rows, "leave": leave(rows, worlds)}
    return out


@torch.no_grad()
def study(path):
    models = json.loads(Path(path).read_text())
    if tuple(m["seed"] for m in models) != r.SEEDS:
        raise ValueError("unexpected model")
    book = z.compile_book()
    cuts, _ = a.compile_cuts()
    old = masses(z.RATES)
    new = masses(NEW)
    return {
        "common_calibration": 8 / 128,
        "results": [run(m, book, cuts, old, new) for m in models],
    }


if __name__ == "__main__":
    r.u.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
