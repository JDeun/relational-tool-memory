"""ZINNIA. Evaluate sealed channel allocations at the device level."""

import json
import sys
from itertools import product
from math import fsum
from pathlib import Path

import rtm_repair_memodaydory_freesia as f

DESIGNS = ("pilot", "same", "adaptive", "cross", "uniform")
GRID = set(product((-1, -0.5, 0, 0.5, 1), repeat=2))
NET = f.FIELDS.index("net")


def split(devices, records, inside):
    return {
        k: [i for i in ids if records[i]["inside"] == inside]
        for k, ids in devices.items()
    }


def difference(a, b, devices):
    """Averages and losses treat repetitions as paired within each device."""
    gaps = {k: fsum(a[i] - b[i] for i in ids) / len(ids) for k, ids in devices.items()}
    total = fsum(gaps.values())
    n = len(gaps)
    low = min((total - gap) / (n - 1) for gap in gaps.values())
    return {
        "mean": round(total / n, 12),
        "min_drop": round(low, 12),
        "strict_drop": low > 0,
        "losses": sorted(int(k) for k, value in gaps.items() if value < 0),
    }


def source_score(records, guesses, inside, outside):
    correct = []
    errors = []
    for item, guess in zip(records, guesses, strict=True):
        g = tuple(guess)
        pair = tuple(item["source"])
        if g not in GRID or (pair in GRID) != item["inside"]:
            raise ValueError("source list or hypothesis outside the declared design")
        correct.append(int(g == pair) if item["inside"] else None)
        errors.append(
            fsum((x - y) ** 2 for x, y in zip(g, pair, strict=True)) / 2
            if not item["inside"]
            else None
        )
    counts = [x for x in correct if x is not None]
    sq = [x for x in errors if x is not None]

    def grouped(values, parts):
        return {
            k: round(fsum(values[i] for i in ids) / len(ids), 12)
            for k, ids in parts.items()
        }

    result = {
        "correct": sum(counts),
        "eligible": len(counts),
        "accuracy": round(sum(counts) / len(counts), 12),
        "outside_n": len(sq),
        "outside_mse": round(fsum(sq) / len(sq), 12),
        "accuracy_by_device": grouped(correct, inside),
        "outside_mse_by_device": grouped(errors, outside),
    }
    return result, correct, errors


def evaluate(gardenia, azalea, begonia):
    records = gardenia["truth"]
    contexts = azalea["contexts"]
    if len(records) != 216 or len(contexts) != 512:
        raise ValueError("expected 216 histories and 512 query contexts")
    devices = f.groups(records, lambda r: r["device"])
    inside = split(devices, records, True)
    outside = split(devices, records, False)
    if len(devices) != 12:
        raise ValueError("expected twelve distinct devices")
    parts = {
        "device": devices,
        "scope": {
            "inside": [i for i, v in enumerate(records) if v["inside"]],
            "outside": [i for i, v in enumerate(records) if not v["inside"]],
        },
    }
    refs = {}
    oracle = {}
    for k, ids in devices.items():
        if len(inside[k]) != 12 or len(outside[k]) != 6:
            raise ValueError("incomplete source strata")
        keys = {(tuple(records[i]["source"]), records[i]["repeat"]) for i in ids}
        if len(keys) != 18 or len({p[0] for p in keys}) != 6:
            raise ValueError("unbalanced device replicates")
        (law,) = {tuple(records[i]["moments"]) for i in ids}
        refs[k] = [f.reference(law, context) for context in contexts]
        oracle[k] = fsum(value for _, value in refs[k]) / len(contexts)

    designs = {}
    hits = {}
    mse = {}
    nets = {}
    for d in DESIGNS:
        check, hits[d], mse[d] = source_score(
            records, begonia["guesses"][d], inside, outside
        )
        methods = {}
        for m in (
            ("mix", "map", "high", "direct")
            if d in ("cross", "uniform")
            else ("mix", "map", "high")
        ):
            codes = begonia["predictions"][d][m]
            stops = begonia["stops"][d][m]
            rows = [
                f.score(code, base, refs[str(r["device"])])
                for r, code, base in zip(records, codes, stops, strict=True)
            ]
            methods[m] = f.summarize(rows, parts)
            nets[d, m] = [v[NET] for v in rows]
        designs[d] = {"hypothesis": check, "methods": methods}

    scopes = {"all": devices, "inside": inside, "outside": outside}

    def compare(left, right):
        return {
            s: difference(nets[left], nets[right], ids) for s, ids in scopes.items()
        }

    margins = {}
    for a, b in (("cross", "same"), ("adaptive", "uniform")):
        margins[f"{a}_vs_{b}"] = {
            "accuracy_inside": difference(hits[a], hits[b], inside),
            "mse_reduction_outside": difference(mse[b], mse[a], outside),
            "mix_net": compare((a, "mix"), (b, "mix")),
            "map_net": compare((a, "map"), (b, "map")),
        }
    for d in ("cross", "uniform"):
        margins[f"{d}_mix_vs_direct"] = compare((d, "mix"), (d, "direct"))
    return {
        "fields": f.FIELDS,
        "fee": f.FEE,
        "devices": len(devices),
        "histories": len(records),
        "contexts": len(contexts),
        "oracle_checks": len(oracle) * len(contexts),
        "oracle_net": round(fsum(oracle.values()) / len(oracle), 12),
        "oracle_by_device": {k: round(v, 12) for k, v in oracle.items()},
        "designs": designs,
        "margins": margins,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
