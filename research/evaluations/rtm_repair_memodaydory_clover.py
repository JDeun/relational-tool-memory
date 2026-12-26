"""CLOVER. Paired allocation comparisons and the effect of revising one record."""

import json
import sys
from math import fsum
from pathlib import Path

import rtm_repair_memodaydory_freesia as f
import rtm_repair_memodaydory_zinnia as z

DESIGNS = ("weighted", "uniform", "same", "edited")
COMMON = ("mix", "map", "high")


def actions(before, after, indices):
    changed = switched = reversed_same = signs = rows = total = 0
    for i in indices:
        rows += before[i] != after[i]
        for x, y in zip(before[i], after[i], strict=True):
            a, b = int(x), int(y)
            total += 1
            changed += a != b
            switched += a // 2 != b // 2
            signs += a % 2 != b % 2
            reversed_same += a != b and a // 2 == b // 2
    return {
        "contexts": total,
        "histories_changed": rows,
        "rules": changed,
        "actions": switched,
        "signs": signs,
        "same_action_signs": reversed_same,
    }


def impact(data, indices):
    guesses = data["guesses"]
    predictions = data["predictions"]
    return {
        "histories": len(indices),
        "hypotheses": sum(
            guesses["weighted"][i] != guesses["edited"][i] for i in indices
        ),
        "methods": {
            m: actions(predictions["weighted"][m], predictions["edited"][m], indices)
            for m in COMMON
        },
    }


def evaluate(aster, lavender, bluebell):
    records = aster["truth"]
    contexts = lavender["contexts"]
    devices = f.groups(records, lambda r: r["device"])
    if len(devices) != 12 or len(contexts) != 512 or len(records) != 216:
        raise ValueError("wrong number of devices, histories, or contexts")
    inside = z.split(devices, records, True)
    outside = z.split(devices, records, False)
    scopes = {"all": devices, "inside": inside, "outside": outside}
    indices = {
        name: [i for group in groups.values() for i in group]
        for name, groups in scopes.items()
    }
    refs = {}
    oracle = {}
    for key, ids in devices.items():
        if len(inside[key]) != 12 or len(outside[key]) != 6:
            raise ValueError("incomplete device strata")
        pairs = {(tuple(records[i]["source"]), records[i]["repeat"]) for i in ids}
        if len(pairs) != 18 or len({p for p, _ in pairs}) != 6:
            raise ValueError("unbalanced source repeats")
        (law,) = {tuple(records[i]["moments"]) for i in ids}
        refs[key] = [f.reference(law, q) for q in contexts]
        oracle[key] = fsum(best for _, best in refs[key]) / len(contexts)
    summaries = {}
    nets = {}
    hits = {}
    errors = {}
    for d in DESIGNS:
        check, hits[d], errors[d] = z.source_score(
            records, bluebell["guesses"][d], inside, outside
        )
        methods = {}
        for m in COMMON + ("direct",) if d in ("weighted", "uniform") else COMMON:
            codes = bluebell["predictions"][d][m]
            stops = bluebell["stops"][d][m]
            rows = [
                f.score(x, y, refs[str(record["device"])])
                for record, x, y in zip(records, codes, stops, strict=True)
            ]
            methods[m] = f.summarize(rows, {"scope": indices, "device": devices})
            nets[d, m] = [row[z.NET] for row in rows]
        summaries[d] = {"hypothesis": check, "methods": methods}

    def compare(left, right):
        return {
            name: z.difference(nets[left], nets[right], groups)
            for name, groups in scopes.items()
        }

    margins = {}
    for other in ("uniform", "same"):
        margins["weighted_vs_" + other] = {
            "accuracy_inside": z.difference(hits["weighted"], hits[other], inside),
            "mse_reduction_outside": z.difference(
                errors[other], errors["weighted"], outside
            ),
            "mix_net": compare(("weighted", "mix"), (other, "mix")),
        }
    margins["weighted_vs_uniform"]["direct_net"] = compare(
        ("weighted", "direct"), ("uniform", "direct")
    )
    margins["weighted_mix_vs_direct"] = compare(
        ("weighted", "mix"), ("weighted", "direct")
    )
    return {
        "fields": f.FIELDS,
        "fee": f.FEE,
        "devices": len(devices),
        "histories": len(records),
        "contexts": len(contexts),
        "oracle_checks": len(devices) * len(contexts),
        "oracle_net": round(fsum(oracle.values()) / len(oracle), 12),
        "oracle_by_device": {k: round(v, 12) for k, v in oracle.items()},
        "designs": summaries,
        "margins": margins,
        "edits": {name: impact(bluebell, ids) for name, ids in indices.items()},
        "edited_minus_weighted": {
            m: compare(("edited", m), ("weighted", m)) for m in COMMON
        },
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
