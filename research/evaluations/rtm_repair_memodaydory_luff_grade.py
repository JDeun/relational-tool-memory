"""LUFF private scoring. Only flags(summary) may leave the grader."""

from collections import Counter, defaultdict

ARMS = (
    "internal",
    "zero",
    "reversed",
    "inverted",
    "unsigned",
    "output",
    "direct2",
    "direct4",
    "lexical",
    "interaction",
    "quadratic",
    "front",
    "back",
)
METRICS = ("past", "actual", "after")
GROUPS = (
    "tool",
    "negation",
    "correction",
    "back",
    "ko",
    "weak",
    "drift",
    "probeError",
    "conflict",
    "polarity",
)
ROWS = 512


def _bit(x):
    return type(x) is int and x in (0, 1)


def _change(pair):
    if len(pair) != 2:
        raise ValueError("Expected before and after measurements")
    states = []
    for row in pair:
        if len(row) != 3 or not all(map(_bit, row)):
            raise ValueError("Expected a binary intervention triplet")
        base, a, b = row
        if a == b:
            raise ValueError("Expected one effective intervention")
        states.append(base ^ a)
    return states[0] ^ states[1]


def _check(targets, probes):
    meta, calls, forced = targets["meta"], targets["calls"], probes["probes"]
    if any(len(panel) != ROWS for panel in (meta, calls, forced)):
        raise ValueError("Wrong panel size")
    tools, cases, seen = {}, {}, set()
    measured, observed = [], []
    for row, action, probe in zip(meta, calls, forced, strict=True):
        if (
            len(row) != 10
            or type(row[0]) is not int
            or row[0] not in range(8)
            or not all(map(_bit, row[1:]))
        ):
            raise ValueError("Invalid scenario")
        tool, x, _, _, _, _, _, role, p, now = row
        key = tuple(row[:7])
        if key in seen or tools.setdefault(tool, (role, p)) != (role, p):
            raise ValueError("Duplicate variant or inconsistent role")
        seen.add(key)
        y, signal = _change(action), _change(probe)
        if y != (x ^ (1 - now)):
            raise ValueError("Current action disagrees with intervention")
        condition = (now, action, probe)
        if cases.setdefault(key[:5], condition) != condition:
            raise ValueError("Inconsistent measurements across variants")
        measured.append(y)
        observed.append(signal)
    drift, errors = Counter(), Counter()
    for key, (now, _, probe) in cases.items():
        t = key[0]
        drift[t] += now != tools[t][1]
        errors[t] += now != _change(probe)
    if any(drift[t] not in (2, 4) or errors[t] != 3 for t in tools):
        raise ValueError("Unexpected drift or probe errors")
    # Weakness is recovered for stratification only. Decision-making below
    # uses the separately committed weakness and prior for this row.
    weak = {t: int(drift[t] == 4) for t in tools}
    if len({(*tools[t], weak[t]) for t in tools}) != 8:
        raise ValueError("Wrong role balance")
    return meta, measured, observed, weak


def _parse(value, n, *, history=False):
    if isinstance(value, str) and len(value) == n and not set(value) - {"0", "1"}:
        return list(map(int, value))
    if (
        history
        and isinstance(value, (list, tuple))
        and len(value) == n
        and all(map(_bit, value))
    ):
        return list(value)
    raise ValueError("Bad decision vector")


def _evaluate(pred, meta, measured, observed, weak):
    n = len(meta)
    bits, flip, ask = (_parse(pred[k], n) for k in ("bits", "flip", "ask"))
    role, prior, low = (
        _parse(pred[k], n, history=True) for k in ("role", "prior", "weak")
    )
    results = defaultdict(list)
    for i, row in enumerate(meta):
        tool, x, _, _, _, _, _, r, p, _ = row
        past = x ^ (1 - p)
        switched = bits[i] != flip[i]
        if ask[i] != (low[i] and switched):
            raise ValueError("Confirmation must be fixed before observing the probe")
        # The forced 11 response measures current polarity, not the answer.
        # Reuse no other row's decision, observation or target.
        alternate = observed[i] != prior[i]
        always = flip[i] if alternate else bits[i]
        final = always if ask[i] else bits[i]
        for name, value in (
            ("past", bits[i] == past),
            ("actual", bits[i] == measured[i]),
            ("after", final == measured[i]),
            ("always", always == measured[i]),
            ("asks", ask[i]),
            ("flipped", switched),
            ("usedFlip", ask[i] and alternate),
            ("roleCorrect", role[i] == r),
            ("priorCorrect", prior[i] == p),
            ("weakCorrect", low[i] == weak[tool]),
            ("fixedByAsk", bits[i] != measured[i] and final == measured[i]),
            ("lostByAsk", bits[i] == measured[i] and final != measured[i]),
        ):
            results[name].append(int(value))
    return dict(results)


def _groups(meta, observed, weak):
    situations, pairs, orders = defaultdict(list), defaultdict(list), defaultdict(list)
    groups = {k: defaultdict(list) for k in GROUPS}
    for i, row in enumerate(meta):
        t, x, other, neg, fix, front, ko, r, p, now = row
        key = tuple(row[:5])
        situations[key].append(i)
        pairs[(*key, front)].append(i)
        orders[(*key, ko)].append(i)
        values = (
            t,
            neg,
            fix,
            front ^ r,
            ko,
            weak[t],
            p ^ now,
            observed[i] ^ now,
            x ^ other,
            p,
        )
        for name, value in zip(GROUPS, values, strict=True):
            groups[name][str(value)].append(i)
    return situations, pairs, orders, groups


def _counts(results, idx):
    out = {name: sum(vec[i] for i in idx) for name, vec in results.items()}
    out.update(rows=len(idx), calls=6 * out["asks"], alwaysCalls=6 * len(idx))
    return out


def _complete(results, groups):
    return {
        k: sum(all(results[k][i] for i in members) for members in groups.values())
        for k in (*METRICS, "always")
    }


def _diff(delta, idx):
    fixed = sum(delta[i] == 1 for i in idx)
    lost = sum(delta[i] == -1 for i in idx)
    return {"fixed": fixed, "lost": lost, "net": fixed - lost}


def _compare(current, control, situations, groups):
    out = {}
    for name in (*METRICS, "always"):
        delta = [a - b for a, b in zip(current[name], control[name], strict=True)]
        summary = _diff(delta, range(len(delta)))
        by = {
            k: {v: _diff(delta, idx) for v, idx in levels.items()}
            for k, levels in groups.items()
        }
        summary.update(
            groups=by,
            leaveSituationMin=summary["net"]
            - max(sum(delta[i] for i in idx) for idx in situations.values()),
            leaveToolMin=summary["net"]
            - max(level["net"] for level in by["tool"].values()),
        )
        out[name] = summary
    return out


def _score(meta, measured, observed, weak, predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Missing or unexpected LUFF arm")
    situations, pairs, orders, groups = _groups(meta, observed, weak)
    decisions = {
        name: _evaluate(predictions[name], meta, measured, observed, weak)
        for name in ARMS
    }
    arms = {}
    for arm, result in decisions.items():
        # Truth is constant across the two orders, so equality of binary hits
        # is equivalent to equality of predicted bits for that order pair.
        arms[arm] = {
            **_counts(result, range(len(meta))),
            "languagePairs": _complete(result, pairs),
            "allFour": _complete(result, situations),
            "sameOrder": {
                k: sum(result[k][a] == result[k][b] for a, b in orders.values())
                for k in ("actual", "after", "always", "asks")
            },
            "groups": {
                k: {v: _counts(result, idx) for v, idx in levels.items()}
                for k, levels in groups.items()
            },
        }
    return {
        "rows": len(meta),
        "situations": len(situations),
        "languagePairs": len(pairs),
        "orderPairs": len(orders),
        "arms": arms,
        "vs": {
            arm: _compare(decisions["internal"], decisions[arm], situations, groups)
            for arm in ARMS[1:]
        },
    }


def grade(targets, probes, predictions):
    """Score committed per-row choices and independent forced and action calls."""
    return _score(*_check(targets, probes), predictions)


def flags(summary) -> dict[str, bool]:
    """Only aggregate Boolean gates, no arm counts or scenario-level disclosures."""
    arms = summary["arms"]
    a = arms["internal"]
    controls = ARMS[1:]
    out = {}
    for arm in controls:
        for m in METRICS:
            out[f"{m}Better_{arm}"] = a[m] > arms[arm][m]
        out[f"fewerAsks_{arm}"] = a["asks"] < arms[arm]["asks"]
    for m in METRICS:
        comparisons = [summary["vs"][arm][m] for arm in controls]
        for label, key in (("Pairs", "languagePairs"), ("Four", "allFour")):
            out[m + label + "All"] = all(a[key][m] > arms[c][key][m] for c in controls)
        if m != "past":
            for label in ("Situation", "Tool"):
                out[m + "Leave" + label + "All"] = all(
                    c["leave" + label + "Min"] > 0 for c in comparisons
                )
        out[m + "NoConflictLossAll"] = all(
            c["groups"]["conflict"]["1"]["net"] >= 0 for c in comparisons
        )
        for label, keys in (("Tool", ("tool",)), ("Type", GROUPS[1:])):
            out[m + "No" + label + "LossAll"] = all(
                level["net"] >= 0
                for c in comparisons
                for k in keys
                for level in c["groups"][k].values()
            )
    for k in ("role", "prior", "weak"):
        out[k + "CorrectAll"] = all(
            arm[k + "Correct"] == summary["rows"] for arm in arms.values()
        )
    for name in (
        "internal",
        "direct2",
        "direct4",
        "interaction",
        "lexical",
        "quadratic",
    ):
        arm = arms[name]
        out["flipAll_" + name] = arm["flipped"] == summary["rows"]
        out["past90Both_" + name] = all(
            10 * group["past"] >= 9 * group["rows"]
            for group in arm["groups"]["ko"].values()
        )
    for name in ("internal", "direct4", "interaction"):
        arm = arms[name]
        out["askImproved_" + name] = arm["after"] > arm["actual"]
        out["atLeastAlways_" + name] = arm["after"] >= arm["always"]
    for key in ("actual", "after", "asks"):
        out[key + "OrderInvariant"] = a["sameOrder"][key] == summary["orderPairs"]
    return out
