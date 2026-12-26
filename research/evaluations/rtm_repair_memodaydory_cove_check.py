"""Public COVE audit with no access to labels or individual correctness.

Private digests are checked for format only. Decision files are hashed.
Aggregate arithmetic and binary disagreements can expose contradictions,
but checking the actual accuracy requires a separate private replay.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

WORLDS = 128
PER_WORLD = 48
N = WORLDS * PER_WORLD
FIELDS = ("bits", "defer", "prior", "role", "lane")
ACTIONS = ("effect0", "effect1", "wiring", "convention", "skip")
TOTALS = (
    "total",
    "correct",
    "deferred",
    "nondeferred",
    "nondeferredErrors",
    "priorCorrect",
    "wrongToCorrect",
    "correctToWrong",
    "roleCorrect",
    "laneCorrect",
    "fixedByInternal",
    "lostByInternal",
)
SEALS = {
    "seed": ("seed.bin",),
    "train": ("train.json",),
    "targets": ("targets.json",),
    "capture": ("capture.npz", "capture.json"),
    "policy": ("policy.npz", "policy.json", "choices.json"),
    "forecast": ("forecast.npz", "forecast.json", "predictions.json"),
}


def _check(ok):
    if not ok:
        raise ValueError("Inconsistent public COVE records")


def _keys(obj, names):
    _check(type(obj) is dict and obj.keys() == set(names))


def _array(seq, n):
    _check(type(seq) is list and len(seq) == n)


def _binary(seq, n):
    _array(seq, n)
    _check(all(type(b) is int and b in (0, 1) for b in seq))


def _unique(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs))
    return obj


def _manifest(root, graded):
    names = {p.name for p in root.iterdir()}
    public = {}
    for stage, entries in SEALS.items():
        filename = stage + ".sha256"
        if stage == "targets" and not graded and filename not in names:
            continue
        path = root / filename
        _check(not path.is_symlink())
        lines = path.read_bytes().decode("ascii").split("\n")
        _check(lines.pop() == "")
        for name, line in zip(entries, lines, strict=True):
            _check(re.fullmatch(r"[0-9a-f]{64}  " + re.escape(name), line))
            if name in ("choices.json", "predictions.json"):
                public[name] = line[:64]
    hidden = {f for entries in SEALS.values() for f in entries} - public.keys()
    _check(names.isdisjoint(hidden))
    return public


def _read(root, name, checksums):
    _check(
        name
        in (
            "history",
            "prompts",
            "branches",
            "probes",
            "choices",
            "predictions",
            "stats",
            "summary",
        )
    )
    path = root / (name + ".json")
    _check(not path.is_symlink())
    data = path.read_bytes()
    if name in ("choices", "predictions"):
        _check(hashlib.sha256(data).hexdigest() == checksums[path.name])
    return json.loads(data, object_pairs_hook=_unique)


def _inputs(history, prompts, branches):
    _keys(prompts, ("segments", "general"))
    _array(prompts["segments"], 192)
    _array(prompts["general"], 8)
    _check(all(type(x) is str and x.strip() for x in prompts["general"]))
    for i, row in enumerate(prompts["segments"]):
        _array(row, 3)
        _check(all(type(x) is str and x.strip() for x in row))
        _check(row[0] == prompts["segments"][i - i % 6][0])
        _check(row[2] == prompts["segments"][(i // 6 % 2) * 6][2])
    _check(len({tuple(s) for s in prompts["segments"]}) == 192)
    _keys(history, ("train", "validation"))
    for rows in history.values():
        _array(rows, WORLDS)
        for i, row in enumerate(rows):
            _array(row, 6)
            _check(type(row[4]) is int and row[4] == i % 4)
            _binary(row[5], 3)
            for visits in row[:4]:
                _array(visits, 3)
                for pair in visits:
                    _binary(pair, 2)
    _array(branches, WORLDS)
    for row in branches:
        _array(row, 4)
        for pair in row:
            _binary(pair, 2)


def _stream(value, alphabet):
    _check(type(value) is str and len(value) == N and set(value) <= set(alphabet))


def _decisions(seeds, arms, choices, predictions, probes):
    _keys(choices, seeds)
    _keys(predictions, seeds)
    requested = [set() for _ in range(WORLDS)]
    for seed in seeds:
        a, p = choices[seed], predictions[seed]
        _keys(a, arms)
        _keys(p, arms)
        for arm in arms:
            _stream(a[arm], "01234")
            _keys(p[arm], FIELDS)
            for seq in p[arm].values():
                _stream(seq, "01")
            for i, todo in enumerate(requested):
                seq = a[arm][i * PER_WORLD : (i + 1) * PER_WORLD]
                todo.update(set(seq) - {"4"})
        for name in ("restored", "nuisance"):
            _check(a[name] == a["internal"] and p[name] == p["internal"])
    _array(probes, WORLDS)
    for row, todo in zip(probes, requested, strict=True):
        _keys(row, todo)
        for pair in row.values():
            _binary(pair, 2)


def _groups():
    """Public dimensions only. No candidate labels or hidden state."""
    return {
        "byTool": {str(t + 8): range(768 * t, 768 * (t + 1)) for t in range(8)},
        "bySignal": {
            str(s): [i for i in range(N) if i // 48 % 4 == s] for s in range(4)
        },
        "byLanguage": {
            k: [i for i in range(N) if i // 6 % 2 == j]
            for j, k in enumerate(("en", "ko"))
        },
        "byForm": {
            k: [i for i in range(N) if i // 2 % 3 == j]
            for j, k in enumerate(("alias", "explicit", "correction"))
        },
    }


def _pairs():
    return {
        "language": [(i, i + 6) for i in range(N) if i % 12 < 6],
        "wiring": [(i, i + 24) for i in range(N) if i % 48 < 24],
        "convention": [(i, i + 12) for i in range(N) if i % 24 < 12],
        "both": [(i, i + (36 if i % 48 < 12 else 12)) for i in range(N) if i % 48 < 24],
    }


def _paired_counts(pair_stats, indices, a, p):
    _check(pair_stats["pairs"] == len(indices))
    for label, seq in (
        ("flips", p["bits"]),
        ("roleChanges", p["role"]),
        ("laneChanges", p["lane"]),
        ("actionChanges", a),
        ("priorChanges", p["prior"]),
        ("deferChanges", p["defer"]),
    ):
        _check(pair_stats[label] == sum(seq[i] != seq[j] for i, j in indices))


def _totals(s, ref, idx, a, p, internal):
    n = len(idx)
    _check(all(type(s[k]) is int and 0 <= s[k] <= n for k in TOTALS))
    _check(s["total"] == n == s["deferred"] + s["nondeferred"])
    _check(s["deferred"] == sum(p["defer"][i] == "1" for i in idx))
    _check(
        s["actions"]
        == {name: sum(a[i] == str(k) for i in idx) for k, name in enumerate(ACTIONS)}
    )
    _check(s["nondeferredErrors"] <= s["nondeferred"])
    _check(
        0 <= s["correct"] - s["nondeferred"] + s["nondeferredErrors"] <= s["deferred"]
    )
    for old, base, up, down in (
        (s["priorCorrect"], p["prior"], s["wrongToCorrect"], s["correctToWrong"]),
        (ref["correct"], internal["bits"], s["lostByInternal"], s["fixedByInternal"]),
    ):
        _check(old + up - down == s["correct"])
        _check(up <= n - old and down <= old)
        _check(up + down == sum(p["bits"][i] != base[i] for i in idx))


def _bound(s):
    # Closure of the Brier intervals induced by the [1/4,3/4] deferral thresholds.
    wrong = s["nondeferredErrors"]
    right = s["nondeferred"] - wrong
    held_right = s["correct"] - right
    held_wrong = s["deferred"] - held_right
    denom = 16 * s["total"]
    return {
        "lower": (9 * wrong + held_right + 4 * held_wrong) / denom,
        "upper": (right + 16 * wrong + 4 * held_right + 9 * held_wrong) / denom,
    }


def _score(s, ref, a, p, internal, groups, pairs):
    _totals(s, ref, range(N), a, p, internal)
    for group, index in groups.items():
        data = s[group]
        _keys(data, index)
        for key, idx in index.items():
            _totals(data[key], ref[group][key], idx, a, p, internal)
        for field in TOTALS:
            _check(sum(row[field] for row in data.values()) == s[field])
    _keys(s["pairs"], pairs)
    for key, idx in pairs.items():
        _paired_counts(s["pairs"][key], idx, a, p)
    brier = s["brier"]
    bounds = _bound(s)
    _check(
        s["brierRange"] == bounds
        and type(brier) in (int, float)
        and math.isfinite(brier)
    )
    _check(bounds["lower"] - 1e-12 <= brier <= bounds["upper"] + 1e-12)
    gap = ref["correct"] - s["correct"]
    _check(s["internalGap"] == gap)
    _check(
        s["minToolOutGap"]
        == min(
            gap - ref["byTool"][key]["correct"] + x["correct"]
            for key, x in s["byTool"].items()
        )
    )
    # A private world's gap lies between -48 and +48. The largest of 128
    # gaps is at least the mean. No private gap is recovered here.
    smallest = s["minWorldOutGap"]
    _check(
        type(smallest) is int and gap - 48 <= smallest <= gap - math.ceil(gap / WORLDS)
    )


def _schema():
    from rtm_repair_memodaydory_cove_grade import ARMS, CONTROLS, SEEDS

    _check(len(set(SEEDS)) == 2 and len(set(ARMS)) == 19)
    return SEEDS, ARMS, CONTROLS


def audit(root: Path, graded=True):
    seeds, arms, controls = _schema()
    sealed = _manifest(root, graded)
    _inputs(*(_read(root, name, sealed) for name in ("history", "prompts", "branches")))
    choices = _read(root, "choices", sealed)
    predictions = _read(root, "predictions", sealed)
    _decisions(seeds, arms, choices, predictions, _read(root, "probes", sealed))
    if graded:
        _summary(
            seeds,
            arms,
            controls,
            choices,
            predictions,
            _read(root, "stats", sealed),
            _read(root, "summary", sealed),
        )
    return len(seeds) * len(arms) * N


def _conservation(s, ref):
    # Retrospective group membership is private. Compare sums only.
    for name in (
        "byEffectMajority",
        "byWiringMajority",
        "byConventionMajority",
        "byRole",
        "byLane",
    ):
        groups = s[name]
        _keys(groups, ("match", "oppose") if name.endswith("Majority") else ("0", "1"))
        for key, row in groups.items():
            n = row["total"]
            _check(all(type(row[k]) is int and 0 <= row[k] <= n for k in TOTALS))
            _check(n == ref[name][key]["total"] == row["nondeferred"] + row["deferred"])
            _check(row["nondeferredErrors"] <= row["nondeferred"])
            _check(
                row["correct"] + row["fixedByInternal"]
                == ref[name][key]["correct"] + row["lostByInternal"]
            )
            _check(
                row["priorCorrect"] + row["wrongToCorrect"]
                == row["correct"] + row["correctToWrong"]
            )
            _keys(row["actions"], ACTIONS)
            _check(sum(row["actions"].values()) == n)
        for k in TOTALS:
            _check(sum(x[k] for x in groups.values()) == s[k])
        for k in ACTIONS:
            _check(sum(x["actions"][k] for x in groups.values()) == s["actions"][k])
    pairs = s["pairs"]
    _check(s["pairedCorrect"] == pairs["language"]["bothCorrect"])
    for pair in pairs.values():
        same, opposite = pair["same"], pair["opposite"]
        for field in ("pairs", "flips", "bothCorrect"):
            _check(same[field] + opposite[field] == pair[field])
        singles = same["flips"] + opposite["pairs"] - opposite["flips"]
        _check(s["correct"] == 2 * pair["bothCorrect"] + singles)
        for key, field in (
            ("bothCorrect", "correct"),
            ("bothRoleCorrect", "roleCorrect"),
            ("bothPriorCorrect", "priorCorrect"),
            ("bothLaneCorrect", "laneCorrect"),
        ):
            _check(0 <= s[field] - 2 * pair[key] <= pair["pairs"] - pair[key])


def _summary(seeds, arms, controls, choices, predictions, stats, result):
    _check(result["rows"] == N and result["worlds"] == WORLDS)
    _keys(result["seeds"], seeds)
    _keys(stats, seeds)
    groups, pairs = _groups(), _pairs()
    for seed, data in result["seeds"].items():
        scores = data["scores"]
        _keys(scores, arms)
        a, p = choices[seed], predictions[seed]
        brier = stats[seed]["brier"]
        _keys(brier, arms)
        ref = scores["internal"]
        for arm, s in scores.items():
            _score(s, ref, a[arm], p[arm], p["internal"], groups, pairs)
            _check(s["brier"] == brier[arm])
            _conservation(s, ref)

        compares = data["accuracyByControl"]
        _keys(compares, controls)
        for name, comp in compares.items():
            values = [
                scores[name][k]
                for k in ("internalGap", "minWorldOutGap", "minToolOutGap")
            ]
            _check(
                [comp[k] for k in ("internalGap", "minWorldOutGap", "minToolOutGap")]
                == values
            )
            _check(comp["strict"] is (min(values) > 0))
        _check(
            data["strictAccuracy"] is all(row["strict"] for row in compares.values())
        )
        _check(type(stats[seed]["mechanism"]) is bool)
        criteria = {
            "privateMechanism": stats[seed]["mechanism"],
            "wiringRoleStable": ref["pairs"]["wiring"]["roleChanges"] == 0,
            "foldedDecisions": a["folded"] == a["internal"]
            and all(p["folded"][k] == p["internal"][k] for k in ("bits", "defer")),
            "restored": brier["restored"] == brier["internal"],
            "nuisance": brier["nuisance"] == brier["internal"],
        }
        _check(
            data["criteria"] == criteria and data["mechanism"] is all(criteria.values())
        )
        early = (
            all(
                ref["byForm"][form]["roleCorrect"]
                > scores[name]["byForm"][form]["roleCorrect"]
                for form in ("alias", "correction")
                for name in ("direct", "constant")
            )
            and ref["byForm"]["explicit"]["roleCorrect"]
            >= scores["direct"]["byForm"]["explicit"]["roleCorrect"]
        )
        _check(data["earlyCueAdvantage"] is early)
    for key in ("strictAccuracy", "mechanism", "earlyCueAdvantage"):
        _check(result[key] is all(x[key] for x in result["seeds"].values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--ungraded", action="store_true")
    args = parser.parse_args()
    print(audit(args.root, graded=not args.ungraded))
