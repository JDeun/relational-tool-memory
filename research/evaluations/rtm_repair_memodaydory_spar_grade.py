"""Private SPAR grading. Only flags() is intended for publication.

Each paired translation is a second view of one intervention, not a second
independent observation. TACK comparisons are descriptive, not hypothesis tests.
"""

from fractions import Fraction as F

TACK = (
    F(12261549015404046854726866220657, 13444476799401701298344187354728),
    F(13752770033752599978971240148873, 14817823737783428524391235314584),
)

ARMS = (
    "embed",
    "layer0",
    "layer2",
    "layer4",
    "layer5",
    "selected",
    "all",
    "lexical",
    "always",
    "first",
    "second",
)
FIELDS = ("change", "active", "needs", "direction")
GROUPS = (
    "byTool",
    "byLanguage",
    "byCorrection",
    "byActive",
    "byNeeds",
    "byConflict",
    "byChange",
    "byLanguageChange",
    "byLanguageConflict",
)


def _bits(data, length):
    if (
        not isinstance(data, (list, tuple))
        or len(data) != length
        or any(type(x) is not int or x not in (0, 1) for x in data)
    ):
        raise ValueError("Expected a fixed-width sequence of bits")


def _shared(triple):
    _bits(triple, 3)
    base, only_a, only_b = triple
    if only_a == only_b:
        raise ValueError("Exactly one intervention must change the observation")
    return only_a ^ base


def _targets(targets, per_tool):
    roles, calls = targets["roles"], targets["calls"]
    if len(roles) != len(calls) or not roles or len(roles) % per_tool:
        raise ValueError("Incomplete targets")
    truths = []
    for i, (role, pair) in enumerate(zip(roles, calls, strict=True)):
        _bits(role, 7)
        if len(pair) != 2:
            raise ValueError("Missing intervention set")
        active, needs, direction, announced, nuisance, correction, language = role
        if i % 2 and (
            roles[i - 1][:-1] != role[:-1]
            or roles[i - 1][-1] == language
            or calls[i - 1] != pair
        ):
            raise ValueError("Translation pair mismatch")
        actual = _shared(pair[0]) ^ _shared(pair[1])
        conflict = nuisance ^ announced
        groups = (
            i // per_tool,
            language,
            correction,
            active,
            needs,
            conflict,
            actual,
            f"{language}/{actual}",
            f"{language}/{conflict}",
        )
        truths.append(
            ((actual, active, needs, direction), announced, tuple(map(str, groups)))
        )
    return truths


def _hits(truths, streams):
    if set(streams) != set(FIELDS) or any(
        type(s) is not str or len(s) != len(truths) or set(s) - {"0", "1"}
        for s in streams.values()
    ):
        raise ValueError("Invalid prediction streams")
    hits = []
    for i, (truth, announced, _) in enumerate(truths):
        change, active, needs, direction = (int(streams[k][i]) for k in FIELDS)
        hits.append(
            {
                "rows": 1,
                "announced": int(change == announced),
                "actual": int(change == truth[0]),
                "active": int(active == truth[1]),
                "needs": int(needs == truth[2]),
                "direction": int(direction == truth[3]),
                "joint": int((change, active, needs, direction) == truth),
            }
        )
    return hits


def _add(pool, data):
    for key, count in data.items():
        pool[key] = pool.get(key, 0) + count


def _grade(targets, predictions, per_tool):
    truths = _targets(targets, per_tool)
    if set(predictions) != set(ARMS):
        raise ValueError("Unexpected prediction arms")
    hits = {arm: _hits(truths, predictions[arm]) for arm in ARMS}
    scores = {}
    selected = hits["selected"]
    for arm, rows in hits.items():
        score = {name: {} for name in GROUPS}
        for i, item in enumerate(rows):
            chosen = selected[i]
            item["fixedBySelected"] = chosen["joint"] * (1 - item["joint"])
            item["lostBySelected"] = item["joint"] * (1 - chosen["joint"])
            _add(score, item)
            for name, key in zip(GROUPS, truths[i][2], strict=True):
                _add(score[name].setdefault(key, {}), item)
        # Withhold both translations together. Positive margins favor selected.
        gap = score["fixedBySelected"] - score["lostBySelected"]
        score["leaveOneToolMinGap"] = min(
            gap - x["fixedBySelected"] + x["lostBySelected"]
            for x in score["byTool"].values()
        )
        pairs = range(0, len(rows), 2)
        score["leaveOnePairMinGap"] = min(
            gap - sum(selected[j]["joint"] - rows[j]["joint"] for j in (i, i + 1))
            for i in pairs
        )
        score["pairJoint"] = sum(rows[i]["joint"] * rows[i + 1]["joint"] for i in pairs)
        scores[arm] = score
    return {"rows": len(truths), "pairs": len(truths) // 2, "scores": scores}


def grade(targets, predictions):
    """Return numerical summaries only. Keep all counts private."""
    if len(targets["roles"]) != 256:
        raise ValueError("Expected 256 rows")
    return _grade(targets, predictions, 32)


def _passes(cell, metric, threshold, strict=False):
    if not cell or not cell["rows"]:
        return False
    value = F(cell[metric], cell["rows"])
    return value > threshold if strict else value >= threshold


def flags(summary):
    """Return only the predeclared Boolean diagnostics."""
    scores = summary["scores"]
    selected = scores["selected"]
    other = [scores[arm] for arm in ARMS if arm != "selected"]
    minimum = F(9, 10)
    above = {
        arm: all(
            _passes(
                scores[arm]["byLanguageChange"].get(f"{lang}/{change}"),
                "actual",
                limit,
                True,
            )
            for lang in (0, 1)
            for change, limit in enumerate(TACK)
        )
        for arm in ARMS
    }
    result = {
        "languageRegimeAboveTack": above["selected"],
        "strictJoint": all(selected["joint"] > x["joint"] for x in other),
        "strictLeaveOneTool": all(x["leaveOneToolMinGap"] > 0 for x in other),
        "strictLeaveOnePair": all(x["leaveOnePairMinGap"] > 0 for x in other),
        "activeBeatsPositions": all(
            selected["active"] > scores[arm]["active"] for arm in ("first", "second")
        ),
        **{
            k + "90": _passes(selected, k, minimum)
            for k in ("announced", "actual", "needs", "direction")
        },
        "conflictBoth90": all(
            _passes(
                selected["byLanguageConflict"].get(f"{lang}/1"), "announced", minimum
            )
            for lang in (0, 1)
        ),
    }
    # Competitors' standalone results are diagnostics, never adoption gates.
    return {
        **result,
        "passed": all(result.values()),
        **{
            "strictVs" + arm: selected["joint"] > scores[arm]["joint"]
            for arm in ARMS
            if arm != "selected"
        },
        **{"languageRegimeAboveTack" + arm: above[arm] for arm in ARMS},
    }
