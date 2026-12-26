"""Private SLOOP grading. Export only flags(summary), never row data or counts."""

from collections import Counter, defaultdict

ARMS = (
    "internal",
    "zero",
    "reversed",
    "inverted",
    "merged",
    "front",
    "back",
    "matched2",
    "matched4",
    "lexical",
    "interaction",
    "output",
)
METRICS = ("notice", "actual", "after")
TYPES = (
    "negation",
    "correction",
    "ko",
    "position",
    "actual",
    "noticeError",
    "conflict",
)
ROWS = 512


def _bit(x):
    return type(x) is int and x in (0, 1)


def _change(calls):
    if len(calls) != 2:
        raise ValueError("Expected previous and current epoch")
    states = []
    for row in calls:
        if len(row) != 3 or not all(map(_bit, row)):
            raise ValueError("Invalid intervention triplet")
        base, flip_a, flip_b = row
        if flip_a == flip_b:
            raise ValueError("Expected exactly one intervention effect")
        states.append(base ^ flip_a)
    return states[0] ^ states[1]


def _validate(meta, calls):
    if len(meta) != ROWS or len(calls) != ROWS:
        raise ValueError("Expected 512 rows")
    actual = []
    seen = set()
    truth = {}
    for row, pair in zip(meta, calls, strict=True):
        if (
            len(row) != 7
            or type(row[0]) is not int
            or row[0] not in range(8)
            or not all(map(_bit, row[1:]))
        ):
            raise ValueError("Invalid SLOOP metadata")
        key = tuple(row)
        if key in seen:
            raise ValueError("Repeated variant")
        seen.add(key)
        change = _change(pair)
        if truth.setdefault(key[:5], change) != change:
            raise ValueError("Variants disagree on actual change")
        actual.append(change)
    errors = Counter(case[0] for case, outcome in truth.items() if outcome != case[1])
    if errors != {tool: 2 for tool in range(8)}:
        raise ValueError("Wrong per-tool notice error count")
    return actual


def _string(bits, n):
    if not isinstance(bits, str) or len(bits) != n or set(bits) - {"0", "1"}:
        raise ValueError("Expected a binary prediction string")
    return [int(x) for x in bits]


def _hits(pred, notice, actual):
    n = len(actual)
    bits = _string(pred["bits"], n)
    ask = _string(pred["ask"], n)
    # Confirmations apply only to this row, and are billed even when redundant.
    matches = [int(x == y) for x, y in zip(bits, actual, strict=True)]
    return {
        "notice": [int(x == y) for x, y in zip(bits, notice, strict=True)],
        "actual": matches,
        "after": [hit | query for hit, query in zip(matches, ask, strict=True)],
        "asks": ask,
    }


def _groups(meta, actual):
    situations, pairs = defaultdict(list), defaultdict(list)
    by = {name: defaultdict(list) for name in ("tool", *TYPES)}
    for i, row in enumerate(meta):
        tool, source, display, neg, correction, pos, ko = row
        situations[tuple(row[:5])].append(i)
        pairs[tuple(row[:6])].append(i)
        values = (
            tool,
            neg,
            correction,
            ko,
            pos,
            actual[i],
            source ^ actual[i],
            source ^ display,
        )
        for group, value in zip(by.values(), values, strict=True):
            group[str(value)].append(i)
    return situations, pairs, by


def _count(hits, indices):
    out = {k: sum(values[i] for i in indices) for k, values in hits.items()}
    out["rows"] = len(indices)
    out["calls"] = 6 * out["asks"]
    out["fixedByAsk"] = out["after"] - out["actual"]
    out["redundantAsks"] = out["asks"] - out["fixedByAsk"]
    return out


def _complete(hits, groups):
    return {
        m: sum(all(hits[m][i] for i in idx) for idx in groups.values()) for m in METRICS
    }


def _delta(diff, indices):
    fixed = sum(diff[i] == 1 for i in indices)
    lost = sum(diff[i] == -1 for i in indices)
    return {"fixed": fixed, "lost": lost, "net": fixed - lost}


def _compare(candidate, control, situations, groups):
    result = {}
    for m in METRICS:
        diff = [x - y for x, y in zip(candidate[m], control[m], strict=True)]
        counts = _delta(diff, range(len(diff)))
        by = {
            group: {key: _delta(diff, idx) for key, idx in levels.items()}
            for group, levels in groups.items()
        }
        counts["groups"] = by
        counts["leaveSituationMin"] = counts["net"] - max(
            sum(diff[i] for i in idx) for idx in situations.values()
        )
        counts["leaveToolMin"] = counts["net"] - max(
            level["net"] for level in by["tool"].values()
        )
        result[m] = counts
    return result


def _score(meta, actual, predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Expected all SLOOP arms")
    notice = [row[1] for row in meta]
    situations, pairs, groups = _groups(meta, actual)
    hits = {a: _hits(predictions[a], notice, actual) for a in ARMS}
    arms = {}
    for arm, outcomes in hits.items():
        arms[arm] = {
            **_count(outcomes, range(len(meta))),
            "languagePairs": _complete(outcomes, pairs),
            "allFour": _complete(outcomes, situations),
            "groups": {
                group: {key: _count(outcomes, idx) for key, idx in levels.items()}
                for group, levels in groups.items()
            },
        }
    return {
        "rows": len(meta),
        "situations": len(situations),
        "languagePairs": len(pairs),
        "arms": arms,
        "vs": {
            arm: _compare(hits["internal"], hits[arm], situations, groups)
            for arm in ARMS[1:]
        },
    }


def grade(targets, predictions):
    """Compute a local summary only after all independent decisions are fixed."""
    meta = targets["meta"]
    actual = _validate(meta, targets["calls"])
    return _score(meta, actual, predictions)


def _notice90(group):
    return group["rows"] > 0 and 10 * group["notice"] >= 9 * group["rows"]


def flags(summary) -> dict[str, bool]:
    """Export only preregistered gates. No individual tool or variant breakdown."""
    arms = summary["arms"]
    internal = arms["internal"]
    groups = internal["groups"]
    controls = ARMS[1:]
    out = {}
    for arm in controls:
        for m in METRICS:
            out[f"{m}Better_{arm}"] = internal[m] > arms[arm][m]
        out[f"fewerAsks_{arm}"] = internal["asks"] < arms[arm]["asks"]
    for m in METRICS:
        comparisons = [summary["vs"][arm][m] for arm in controls]
        if m != "notice":
            for name in ("Situation", "Tool"):
                out[f"{m}Leave{name}All"] = all(
                    item[f"leave{name}Min"] > 0 for item in comparisons
                )
        for label, field in (("Pairs", "languagePairs"), ("Four", "allFour")):
            out[f"{m}{label}All"] = all(
                internal[field][m] > arms[a][field][m] for a in controls
            )
        for label, keys in (("Tool", ("tool",)), ("Type", TYPES)):
            out[f"{m}No{label}LossAll"] = all(
                level["net"] >= 0
                for item in comparisons
                for key in keys
                for level in item["groups"][key].values()
            )
    for arm in ("internal", "matched2", "matched4", "zero", "lexical", "interaction"):
        out[f"notice90Both_{arm}"] = all(
            _notice90(arms[arm]["groups"]["ko"][language]) for language in ("0", "1")
        )
    out["notice90En"] = _notice90(groups["ko"]["0"])
    out["notice90Ko"] = _notice90(groups["ko"]["1"])
    for key in ("conflict", "negation", "correction"):
        out["notice90" + key.capitalize()] = _notice90(groups[key]["1"])
    return out
