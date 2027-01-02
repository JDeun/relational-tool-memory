"""SARGAS. Price uncertain event linkage without sharing any target observations."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from math import floor, fsum
from pathlib import Path

import rtm_repair_memodaydory_alkaid as v
import rtm_repair_memodaydory_menkar as d
import rtm_repair_memodaydory_ruchbah as r
import torch

USES = {"now": 256, "next": 1024}
DEVICES = ("fresh", "original")
FIELDS = ("net", "F", "cause", "probe", "prob7", "prob8", "cost_mu")


def laws():
    return {k: z for k, z in v.a.laws().items() if k in DEVICES}


def reports():
    result = {
        "ignore": (0, [(int(j == 32),) * 2 for j in range(65)]),
        "known": (0, [(int(j == 0), int(j == 64)) for j in range(65)]),
    }
    for n, hard in product(d.N, (False, True)):
        result[("hard" if hard else "soft") + str(n)] = (n, d.bins(n, hard))
    return result


def policies(book, qs, counts, n, k):
    choices = []
    for i in range(0, 40, 5):
        freq = [
            (64 - k) * a + k * b
            for a, b in zip(counts[0][i : i + 5], counts[1][i : i + 5], strict=True)
        ]
        choices.append(v.decide(v.bets(book, qs[i : i + 5], freq), n))
    return choices


def aggregate(grid, weights):
    out = {}
    for i, name in enumerate(DEVICES):
        out[name] = {
            key: fsum(
                pair[i] * float(entry[name][key])
                for pair, entry in zip(weights, grid, strict=True)
            )
            for key in FIELDS
        }
    out["both"] = {
        key: (out["fresh"][key] + out["original"][key]) / 2 for key in FIELDS
    }
    return out


def first(n, gain):
    if n == 0 or gain <= 1e-14:
        return None
    return floor(n / (128 * gain)) + 1


def compare(book, worlds, schemes, counts, h, arr):
    n = USES[h]
    grid = []
    decisions = []
    for k, values in enumerate(arr):
        qs = list(map(Q, values))
        choices = policies(book, qs, counts, n, k)
        decisions.append(choices)
        grid.append(
            {name: v.price(book, worlds[name][h], qs, choices, n) for name in DEVICES}
        )
    baseline = list(map(Q, arr[32]))
    skipped = {
        name: v.price(book, worlds[name][h], baseline, [0] * 8, 0) for name in DEVICES
    }
    stats = {"skip": aggregate([skipped], [(1, 1)])}
    for key, (size, weights) in schemes.items():
        stat = aggregate(grid, weights)
        for name, fields in stat.items():
            gain = fields["net"] - (
                stats["ignore"][name]["net"] if key != "ignore" else fields["net"]
            )
            fields["over_ignore_mu"] = gain * 10**6
            fields["over_skip_mu"] = (
                fields["net"] - stats["skip"][name]["net"]
            ) * 10**6
            fields["first_use"] = first(size, gain)
        stats[key] = stat
    return {"stats": stats, "actions": decisions}


@torch.no_grad()
def study(models):
    book = v.a.z.compile_book()
    schemes = reports()
    worlds = laws()
    x = torch.cat([r.inputs(torch.arange(40), k / 64) for k in range(65)])
    rows = []
    for model in models:
        seed = model["seed"]
        ctx = r.u.context(seed, x)
        out = {}
        for key in (*r.DIMS, "exact"):
            t = torch.tensor(
                model["weights"]["matrix" if key == "exact" else key], dtype=r.u.DT
            )
            pred = r.predict(ctx, x, t, key).reshape(65, 40, 2)
            out[key] = {
                h: compare(
                    book, worlds, schemes, model["counts"], h, pred[:, :, j].tolist()
                )
                for j, h in enumerate(USES)
            }
        rows.append(
            {"seed": seed, "scores": out, "exact_match": out["matrix"] == out["exact"]}
        )
    return rows


if __name__ == "__main__":
    r.u.setup()
    print(
        json.dumps(
            study(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            allow_nan=False,
        )
    )
