"""Grade only after all outputs have been sealed. Never dump questions or target answers."""

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rtm_bfcl_validate import LEX, gold, load_all

VIEWS = ("full", "name", "anonymous", "noargs")
ARMS = ("base", "middle", "copy", "aligned", "swap", "slot")
PAIRED = ("first", "second", "both", "mean")


def best(values):
    return max(range(len(values)), key=values.__getitem__)


def winner(e, key):
    v = e["scores"][key]
    return e["order"][best(v)]


def paired(e1, e2, method):
    # Treat ordering A as the tie breaker for a two-view combination.
    keys = ("middle", "base") if method == "external" else (method,)

    def v(e):
        return [
            math.fsum(e["scores"][k][j] for k in keys) / len(keys)
            for j in range(len(e["order"]))
        ]

    a, b = v(e1), v(e2)
    ia, ib = e1["order"], e2["order"]
    aligned = [(score + b[ib.index(c)]) / 2 for score, c in zip(a, ia, strict=True)]
    return (
        ia[best(a)],
        ib[best(b)],
        ia[best(aligned)],
        best(a) == best(b),
        a.count(max(a)) > 1,
        b.count(max(b)) > 1,
        aligned.count(max(aligned)) > 1,
    )


def counts(answer, choice):
    a, b, m, slot, ta, tb, tm = choice
    return {
        k: int(v)
        for k, v in {
            "first": a == answer,
            "second": b == answer,
            "both": a == b == answer,
            "mean": m == answer,
            "same_candidate": a == b,
            "same_slot": slot,
            "first_tie": ta,
            "second_tie": tb,
            "mean_tie": tm,
            "one": (a == answer) != (b == answer),
            "neither": a != answer and b != answer,
        }.items()
    }


def score_one(data, i, y):
    scores = {}
    ablations = {}
    lx = data["lexical"][i]
    for key in sorted(LEX):
        scores[key] = counts(y, paired(lx["full"], lx["rotated"], key))
        ablations[key] = {view: int(winner(lx[view], key) == y) for view in VIEWS}
    for tag in ("06", "17"):
        views = data["q" + tag + "-pair"][i]
        for method in ARMS + ("external",):
            out = paired(views["full"], views["rotated"], method)
            scores[tag + "_" + method] = counts(y, out)
        assert scores[tag + "_base"]["both"] == scores[tag + "_copy"]["both"]
        assert scores[tag + "_base"]["first"] == scores[tag + "_copy"]["first"]
        assert scores[tag + "_base"]["second"] == scores[tag + "_copy"]["second"]
        if tag == "06":
            inputs = {**views, **data["q06-fields"][i]}
            ablations["06_base"] = {
                v: int(winner(inputs[v], "base") == y) for v in VIEWS
            }
    full = lx["full"]["order"]
    second = lx["rotated"]["order"]
    return {
        "scores": scores,
        "ablate": ablations,
        "size": len(full),
        "initial": full.index(y),
        "next": second.index(y),
        "original": y,
    }


def comparisons():
    for tag in ("06", "17"):
        for other in ("base", "slot", "swap", "external", "middle"):
            yield tag + "_aligned", tag + "_" + other
        for model in ("base", "aligned"):
            for method in sorted(LEX):
                yield tag + "_" + model, method
    yield "17_base", "06_base"
    yield "17_aligned", "06_aligned"


def compare(a, b, g):
    result = {}
    for k in PAIRED:
        diff = [x[k] - y[k] for x, y in zip(a, b, strict=True)]
        by_group = Counter()
        for j, v in zip(g, diff, strict=True):
            by_group[j] += v
        total = sum(diff)
        result[k] = {
            "gap": total,
            "gain": diff.count(1),
            "loss": diff.count(-1),
            "leave_group_min": min(total - d for d in by_group.values())
            if len(by_group) > 1
            else None,
            "leave_group_max": max(total - d for d in by_group.values())
            if len(by_group) > 1
            else None,
        }
    return result


def aggregate(rows, g):
    scores = defaultdict(Counter)
    ablate = defaultdict(Counter)
    positions = defaultdict(Counter)
    for row in rows:
        for m, c in row["scores"].items():
            scores[m].update(c)
        for m, z in row["ablate"].items():
            ablate[m].update(z)
            for key in VIEWS[1:]:
                ablate[m]["full_only_against_" + key] += int(z["full"] and not z[key])
                ablate[m]["alternative_only_against_full_" + key] += int(
                    z[key] and not z["full"]
                )
        for pos in ("original", "initial", "next"):
            positions[pos][row[pos]] += 1
    for c in scores.values():
        assert c["both"] + c["one"] + c["neither"] == len(rows)
        assert c["first"] + c["second"] == 2 * c["both"] + c["one"]
    differences = {
        a + "_vs_" + b: compare(
            [r["scores"][a] for r in rows], [r["scores"][b] for r in rows], g
        )
        for a, b in comparisons()
    }
    return {
        "n": len(rows),
        "groups": len(set(g)),
        "scores": scores,
        "fields": ablate,
        "positions": positions,
        "differences": differences,
    }


def subsets(groups, records):
    main = Counter(groups).most_common(1)[0][0]
    masks = {
        "all": [True] * len(groups),
        "large": [k == main for k in groups],
        "rest": [k != main for k in groups],
        **{str(c): [r["size"] == c for r in records] for c in [2, 3, 4]},
    }
    parts = {}
    for k, mask in masks.items():
        indices = [i for i, b in enumerate(mask) if b]
        parts[k] = aggregate(
            [records[i] for i in indices], [groups[i] for i in indices]
        )
    return parts


def passing(parts, tag):
    checks = []
    for m in ("base", "slot"):
        for metric in ("both", "mean"):
            for part in ("all", "large", "rest"):
                delta = parts[part]["differences"][
                    tag + "_aligned_vs_" + tag + "_" + m
                ][metric]
                success = delta["gap"] > 0 and (
                    part != "all" or delta["leave_group_min"] > 0
                )
                if not success:
                    checks.append([part, m, metric])
    return {"passed": not checks, "failures": checks}


def summarize_questions(data):
    sizes = defaultdict(list)
    for name in ("q06-pair", "q06-fields"):
        for views in data[name]:
            for v, entry in views.items():
                sizes[v].append(entry["tokens"])
    return {
        k: {
            "n": len(values),
            "total": sum(values),
            "max": max(values),
            "min": min(values),
            "p50": sorted(values)[99],
            "p95": sorted(values)[189],
        }
        for k, values in sizes.items()
    }


def score(q, a):
    rows, g, meta, data = load_all(q)
    y = gold(rows, a)
    records = [score_one(data, i, v) for i, v in enumerate(y)]
    parts = subsets(g, records)
    conditions = {t: passing(parts, t) for t in ("06", "17")}
    return {
        "sha256": {
            k: hashlib.sha256(x).hexdigest()
            for k, x in (("questions", q), ("answers", a))
        },
        "sources": meta,
        "parts": parts,
        "tokens": summarize_questions(data),
        "gate": conditions,
        "continue_candidate": all(v["passed"] for v in conditions.values()),
    }


if __name__ == "__main__":
    q, a = [Path(x).read_bytes() for x in sys.argv[1:]]
    print(
        json.dumps(
            score(q, a), ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2
        )
    )
