"""Public JETTY integrity checks without labels or private stale indicators.

Public stream hashes, visible subgroups, pair changes, and conservation of
reported totals are verifiable. Private digests are syntax-checked only.
Private grading is required to establish the accuracy of those totals.
"""

import argparse
import json
from pathlib import Path

import rtm_repair_memodaydory_cove_check as c
from rtm_repair_memodaydory_jetty_grade import _FIELDS, ARMS, CONTROLS, SEEDS

_CHANGES = ("changed", "stable")
_CONFLICTS = ("stale", "noise", "agree")
_GAPS = ("internalGap", "minWorldOutGap", "minToolOutGap")


def _check(condition):
    if not condition:
        raise ValueError("Inconsistent public JETTY records")


def _inputs(history, prompts, branches):
    c._keys(prompts, ("segments", "general"))
    c._array(prompts["segments"], 192)
    common = []
    for row in prompts["segments"]:
        c._array(row, 4)
        _check(all(type(x) is str and x.strip() for x in row))
        marker, first, second, tail = row
        # COVE checks the marker, tail, language layout, uniqueness, histories
        # and branches. Preserve clause boundaries in the combined body key.
        common.append([marker, json.dumps([first, second]), tail])
    c._inputs(history, {**prompts, "segments": common}, branches)


def _groups():
    groups = c._groups()
    position = {"first": [], "second": []}
    for i in range(c.N):
        # Only the public experimental allocation enters this grouping.
        odd_tool = (i // (16 * c.PER_WORLD)) % 2
        explicit = i % 6 in (2, 3)
        position["second" if odd_tool ^ explicit else "first"].append(i)
    groups["byEffective"] = position
    return groups


def _counts(row, reference):
    n = row["total"]
    _check(all(type(row[k]) is int and 0 <= row[k] <= n for k in c.TOTALS))
    _check(n == reference["total"] == row["deferred"] + row["nondeferred"])
    _check(n % c.PER_WORLD == 0)
    answered = row["nondeferred"]
    errors = row["nondeferredErrors"]
    _check(
        errors <= answered
        and 0 <= row["correct"] - answered + errors <= row["deferred"]
    )
    _check(row["nondeferredErrorRate"] == (errors / answered if answered else None))
    _check(
        row["priorCorrect"] + row["wrongToCorrect"]
        == row["correct"] + row["correctToWrong"]
    )
    _check(
        row["correct"] + row["fixedByInternal"]
        == reference["correct"] + row["lostByInternal"]
    )
    c._keys(row["actions"], c.ACTIONS)
    _check(all(type(v) is int and 0 <= v <= n for v in row["actions"].values()))
    _check(sum(row["actions"].values()) == n)


def _changes(score, ref):
    # The two retrospective partitions contain whole worlds. Do not assign
    # any public stream row to a hidden subgroup.
    for name, keys in (("byChange", _CHANGES), ("byChangeConflict", _CONFLICTS)):
        part = score[name]
        c._keys(part, keys)
        for key, row in part.items():
            _counts(row, ref[name][key])
        for field in c.TOTALS:
            _check(sum(x[field] for x in part.values()) == score[field])
        for action in c.ACTIONS:
            _check(
                sum(x["actions"][action] for x in part.values())
                == score["actions"][action]
            )

    # A conflict due to drift is contained in the changed group. A conflict
    # without drift lies in the stable group. Agreement can span both.
    def columns(row):
        return {**{field: row[field] for field in c.TOTALS}, **row["actions"]}

    conflict = {k: columns(row) for k, row in score["byChangeConflict"].items()}
    majority = {k: columns(row) for k, row in score["byConventionMajority"].items()}
    change = {k: columns(row) for k, row in score["byChange"].items()}
    _check(conflict["agree"] == majority["match"])
    for field in (*c.TOTALS, *c.ACTIONS):
        stale = conflict["stale"][field]
        noise = conflict["noise"][field]
        _check(stale + noise == majority["oppose"][field])
        _check(stale <= change["changed"][field] and noise <= change["stable"][field])


def _flags(data, stats, choices, predictions):
    scores = data["scores"]
    ref = scores["internal"]
    gains = {
        k: ref["byChange"][k]["correct"] - scores["fixed"]["byChange"][k]["correct"]
        for k in _CHANGES
    }
    _check(data["softMinusFixed"] == gains)
    _check(sum(gains.values()) == scores["fixed"]["internalGap"])
    expected = (
        all(
            ref["byForm"]["correction"]["roleCorrect"]
            > scores[k]["byForm"]["correction"]["roleCorrect"]
            for k in ("direct", "wrong")
        )
        and ref["byForm"]["explicit"]["roleCorrect"]
        >= scores["direct"]["byForm"]["explicit"]["roleCorrect"]
    )
    _check(data["earlyCueAdvantage"] is expected)
    compare = data["accuracyByControl"]
    c._keys(compare, CONTROLS)
    for arm, entry in compare.items():
        gaps = [scores[arm][k] for k in _GAPS]
        _check([entry[k] for k in _GAPS] == gaps and entry["strict"] is (min(gaps) > 0))
    _check(data["strictAccuracy"] is all(entry["strict"] for entry in compare.values()))
    _check(type(stats["mechanism"]) is bool)
    # The common decision check already enforces exact restored and
    # nuisance identity of all five streams and the selected action.
    criteria = {
        "privateMechanism": stats["mechanism"],
        "wiringRoleStable": ref["pairs"]["wiring"]["roleChanges"] == 0,
        "foldedDecisions": choices["internal"] == choices["folded"]
        and all(
            predictions["internal"][k] == predictions["folded"][k]
            for k in ("bits", "defer")
        ),
        "restored": ref["brier"] == scores["restored"]["brier"],
        "nuisance": ref["brier"] == scores["nuisance"]["brier"],
    }
    _check(data["criteria"] == criteria and data["mechanism"] is all(criteria.values()))


def _summary(result, stats, choices, predictions):
    _check(result["rows"] == c.N and result["worlds"] == c.WORLDS)
    c._keys(result["seeds"], SEEDS)
    c._keys(stats, SEEDS)
    groups, pairs = _groups(), c._pairs()
    for seed, data in result["seeds"].items():
        scores = data["scores"]
        c._keys(scores, ARMS)
        c._keys(stats[seed]["brier"], ARMS)
        ref = scores["internal"]
        a, p = choices[seed], predictions[seed]
        for arm, s in scores.items():
            _check(s["brier"] == stats[seed]["brier"][arm])
            c._score(s, ref, a[arm], p[arm], p["internal"], groups, pairs)
            c._conservation(s, ref)
            _changes(s, ref)
        _flags(data, stats[seed], a, p)
    for key in ("strictAccuracy", "mechanism", "earlyCueAdvantage"):
        _check(result[key] is all(data[key] for data in result["seeds"].values()))


def audit(root: Path, graded=True):
    _check(len(SEEDS) == len(set(SEEDS)) == 2 and len(ARMS) == len(set(ARMS)) == 24)
    _check(_FIELDS == c.FIELDS and c.N == 6144)
    sealed = c._manifest(root, graded)
    _inputs(*(c._read(root, f, sealed) for f in ("history", "prompts", "branches")))
    a = c._read(root, "choices", sealed)
    p = c._read(root, "predictions", sealed)
    c._decisions(SEEDS, ARMS, a, p, c._read(root, "probes", sealed))
    if graded:
        _summary(c._read(root, "summary", sealed), c._read(root, "stats", sealed), a, p)
    return len(SEEDS) * len(ARMS) * c.N


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--ungraded", action="store_true")
    args = parser.parse_args()
    print(audit(args.root, graded=not args.ungraded))
