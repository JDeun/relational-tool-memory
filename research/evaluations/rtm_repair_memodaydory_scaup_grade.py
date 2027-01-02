"""SCAUP. Private scoring of committed decisions and fixed Boolean comparisons.

Each arm sees the passive reading. Its own precommitted action selects at
most one further signal. Intervention labels are used only by the grader.
Matches, exclusions and costs operate on the same underlying situations.
"""

from collections import Counter, defaultdict
from typing import NamedTuple

ARMS = (
    "internal",
    "emb",
    "l0",
    "l2",
    "l4",
    "direct0",
    "direct2",
    "mlp",
    "pooled",
    "removed",
    "opposite",
    "full",
    "fold",
    "stop",
    "alwaysS",
    "alwaysCmd",
    "alwaysBest",
    "flat",
    "frozen",
)
ARCHITECTURES = ARMS[1:13]
POLICIES = ARMS[13:]
STAGES = ("base", "early", "after")
GATES = ("after", "pairs", "modePairs", "leave", "leaveTool")
METRICS = ("base", "early", *GATES)
STRATA = {
    "switched": ("switch", "1"),
    "held": ("switch", "0"),
    **{
        prefix + suffix: (prefix + "Valid", key)
        for prefix in ("source", "command", "a", "b")
        for suffix, key in (("Valid", "1"), ("Invalid", "0"))
    },
}
GROUPS = (
    "tool",
    "ko",
    "order",
    "background",
    "negated",
    "edit",
    "force",
    "switch",
    "sourceValid",
    "commandValid",
    "aValid",
    "bValid",
    "ask",
    "route",
    "chosenValid",
    "switchSource",
)
FIELDS = {"base": (), "early": (2,), "action": (2,), "bits": (2, 2), "route": (2, 2)}
ALLOWED = {
    "stop": (0,),
    "alwaysS": (1,),
    "alwaysCmd": (2, 3),
    "alwaysBest": (1, 2, 3),
    "frozen": (0, 2, 3),
}
ROWS = 256
FLAG_COUNT = (
    (len(METRICS) + len(STRATA)) * (len(ARCHITECTURES) + 1)
    + len(GROUPS)
    + 6 * len(POLICIES)
    + 2 * len(ARMS)
    + 8
    + 8
    + 4
    + 3
)


def _check(value, shape, limit=2):
    if not shape:
        if type(value) is not int or not 0 <= value < limit:
            raise ValueError("Invalid integer entry")
        return
    if not isinstance(value, (tuple, list)) or len(value) != shape[0]:
        raise ValueError("Invalid table dimensions")
    for x in value:
        _check(x, shape[1:], limit)


def _validate_predictions(predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Unexpected SCAUP arms")
    for name in ARMS:
        p = predictions[name]
        for key, tail in FIELDS.items():
            _check(p[key], (ROWS, 2, *tail), 4 if key in ("action", "route") else 2)
        for i, row in enumerate(p["action"]):
            for m, policy in enumerate(row):
                for z, a in enumerate(policy):
                    if a not in ALLOWED.get(name, range(4)):
                        raise ValueError("Action conflicts with fixed policy")
                    if not a:
                        for field in ("bits", "route"):
                            x, y = p[field][i][m][z]
                            if x != y:
                                raise ValueError(
                                    "Unrequested signal changes answer or route"
                                )


class Case(NamedTuple):
    row: int
    mode: int
    meta: tuple
    switch: int
    target: int
    changed: tuple
    signal: tuple


def _answers(a, b, c, source, sign):
    def finish(x):
        return (x, x ^ 1, 0, 1)[c] ^ sign

    selected = (a, b)[source]
    return finish(selected), (
        finish((b, a)[source]),
        finish((a ^ 1, b)[source]),
        finish((a, b ^ 1)[source]),
    )


def _observations(targets, probes):
    meta, modes = targets["meta"], targets["modes"]
    if len(meta) != ROWS or len(modes) != 8:
        raise ValueError("Unbalanced split")
    for tool in modes:
        if len(tool) != 2 or any(len(x) < 3 for x in tool):
            raise ValueError("Invalid tool modes")
        for x in tool:
            _check(x[:3], (3,))
        if tool[0][0] == tool[1][0]:
            raise ValueError("Tool modes must use opposite starting sources")
    for key in ("actual", "switch"):
        _check(targets[key], (ROWS, 2))
    _check(targets["interventions"], (ROWS, 2, 3))
    _check(probes["signal"], (ROWS, 2, 4))
    seen, shared = set(), {}
    counts = defaultdict(Counter)
    cases = []
    for i, row in enumerate(meta):
        _check(row, (8,), 8)
        t, a, b, c, ko, order, bg, negated = row
        _check((a, b, ko, order, bg, negated), (6,))
        key = (t, a, b, c, ko)
        if c > 3 or key in seen:
            raise ValueError("Duplicate or invalid situation")
        seen.add(key)
        for m, mode in enumerate(modes[t]):
            role, sign, _ = mode[:3]
            switch = targets["switch"][i][m]
            source = role ^ switch
            y, interventions = _answers(a, b, c, source, sign)
            if y != targets["actual"][i][m] or interventions != tuple(
                targets["interventions"][i][m]
            ):
                raise ValueError("Intervention labels do not match the structural law")
            signal = tuple(probes["signal"][i][m])
            fact = (switch, signal)
            if shared.setdefault((t, a, b, c, m), fact) != fact:
                raise ValueError("Translations have different observations")
            if not ko:
                counts[t, m]["switch"] += switch
                for j, x in enumerate((source, source, a, b)):
                    counts[t, m][j] += x ^ signal[j]
            cases.append(
                Case(
                    i,
                    m,
                    tuple(row),
                    switch,
                    y,
                    tuple(x ^ y for x in interventions),
                    signal,
                )
            )
    for t, tool in enumerate(modes):
        for m, mode in enumerate(tool):
            ctr = counts[t, m]
            if ctr["switch"] != (6 if mode[2] else 2) or tuple(
                ctr[j] for j in range(4)
            ) != (4, 1, 2, 2):
                raise ValueError("Incorrect switch or error counts")
    return cases


def _read(case, pred):
    i, m = case.row, case.mode
    z = case.signal[0]
    action = pred["action"][i][m][z]
    reply = case.signal[action] if action else 0
    return (
        pred["base"][i][m],
        pred["early"][i][m][z],
        pred["bits"][i][m][z][reply],
        action,
        pred["route"][i][m][z][reply],
    )


def _groups(cases, values):
    groups = {k: defaultdict(list) for k in GROUPS}
    for j, (case, entry) in enumerate(zip(cases, values, strict=True)):
        t, _, _, c, ko, order, bg, neg = case.meta
        action, route = entry[-2:]
        s, a, b = case.changed
        levels = (
            t,
            ko,
            order,
            bg,
            neg,
            c,
            int(c >= 2),
            case.switch,
            s,
            a | b,
            a,
            b,
            action,
            route,
            case.changed[action - 1] if action else "none",
            f"{case.switch}/{s}",
        )
        for key, value in zip(GROUPS, levels, strict=True):
            groups[key][str(value)].append(j)
    return groups


def _delta(left, right, indices):
    fixed = lost = 0
    for i in indices:
        fixed += left[i] and not right[i]
        lost += right[i] and not left[i]
    return {"fixed": fixed, "lost": lost, "net": fixed - lost}


def _compare(left, right, groups, situations):
    item = _delta(left, right, range(len(left)))
    item["groups"] = {
        k: {v: _delta(left, right, ids) for v, ids in group.items()}
        for k, group in groups.items()
    }
    item["leaveMin"] = item["net"] - max(
        _delta(left, right, ids)["net"] for ids in situations.values()
    )
    item["leaveToolMin"] = item["net"] - max(
        x["net"] for x in item["groups"]["tool"].values()
    )
    return item


def _both(scores, groups):
    return {
        stage: sum(v[i] and v[j] for i, j in groups.values())
        for stage, v in scores.items()
    }


def _arm(cases, values, situations, languages, modes):
    scores = {
        stage: [entry[j] == c.target for c, entry in zip(cases, values, strict=True)]
        for j, stage in enumerate(STAGES)
    }
    groups = _groups(cases, values)
    types = Counter(x[3] for x in values)
    calls = len(cases) - types[0]
    hits = {k: sum(v) for k, v in scores.items()}
    pairs, mode_pairs = _both(scores, languages), _both(scores, modes)
    return (
        {
            **hits,
            "pairs": pairs["after"],
            "modePairs": mode_pairs["after"],
            "pairHits": pairs,
            "modeHits": mode_pairs,
            "calls": calls,
            "actions": {
                k: types[i] for i, k in enumerate(("stop", "source", "A", "B"))
            },
            "routes": {str(i): len(groups["route"].get(str(i), ())) for i in range(4)},
            "utility64": {
                k: 64 * v - (calls if k == "after" else 0) for k, v in hits.items()
            },
            "passiveChange": _compare(
                scores["early"], scores["base"], groups, situations
            ),
            "activeChange": _compare(
                scores["after"], scores["early"], groups, situations
            ),
        },
        scores,
        groups,
    )


def grade(targets, probes, predictions):
    """Private aggregates. Never serialize this return value outside the device."""
    _validate_predictions(predictions)
    cases = _observations(targets, probes)
    situations, languages, modes = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    for j, c in enumerate(cases):
        key = c.meta[:4]
        situations[key].append(j)
        languages[key, c.mode].append(j)
        modes[c.row].append(j)
    if any(
        len(v) != n
        for group, n in ((situations, 4), (languages, 2), (modes, 2))
        for v in group.values()
    ):
        raise ValueError("Unmatched situations or paired judgments")
    arms, vs = {}, {}
    for name in ARMS:
        values = [_read(c, predictions[name]) for c in cases]
        arms[name], scores, groups = _arm(cases, values, situations, languages, modes)
        if name == "internal":
            base, reference = scores, groups
        else:
            # Conditions involving the choice always refer to the internal
            # request on both sides. Own-arm changes use own-arm choices.
            vs[name] = {
                k: _compare(base[k], scores[k], reference, situations) for k in STAGES
            }
    return {
        "situations": len(situations),
        "questions": len(cases),
        "pairs": len(languages),
        "modePairs": len(modes),
        "arms": arms,
        "vs": vs,
        "fold": {
            k: predictions["internal"][k] == predictions["fold"][k] for k in FIELDS
        },
    }


def flags(summary):
    """Return only fixed aggregate comparisons. Restoration is a separate gate."""
    arms, vs = summary["arms"], summary["vs"]
    own = arms["internal"]
    out = {}
    for metric in (*METRICS, *STRATA):
        for name in ARCHITECTURES:
            delta = vs[name]["after"]
            if metric in STRATA:
                group, level = STRATA[metric]
                better = delta["groups"][group].get(level, {}).get("net", 0) > 0
            elif metric in ("leave", "leaveTool"):
                better = delta[metric + "Min"] > 0
            else:
                better = own[metric] > arms[name][metric]
            out[metric + "Better_" + name] = better
        out[metric + "All"] = all(out[metric + "Better_" + k] for k in ARCHITECTURES)
    for group in GROUPS:
        out["afterNoLoss_" + group] = all(
            v["net"] >= 0
            for k in ARCHITECTURES
            for v in vs[k]["after"]["groups"][group].values()
        )
    for name in POLICIES:
        other = arms[name]
        for metric, label in (
            ("after", "After"),
            ("pairs", "Pairs"),
            ("modePairs", "ModePairs"),
        ):
            out["policy" + label + "Better_" + name] = own[metric] > other[metric]
        out["policyUtilityBetter_" + name] = (
            own["utility64"]["after"] > other["utility64"]["after"]
        )
        out["policyUtilityAtLeast_" + name] = (
            own["utility64"]["after"] >= other["utility64"]["after"]
        )
        out["policyFewerCalls_" + name] = own["calls"] < other["calls"]
    for name, row in arms.items():
        net = row["utility64"]
        out["utilityAtLeastEarly_" + name] = net["after"] >= net["early"]
        out["utilityBetterEarly_" + name] = net["after"] > net["early"]
    for stem in ("passive", "active"):
        change = own[stem + "Change"]
        out[stem + "Better"] = change["net"] > 0
        out[stem + "AtLeast"] = change["net"] >= 0
        out[stem + "Fixed"] = change["fixed"] > 0
        out[stem + "Lost"] = change["lost"] > 0
    for field in FIELDS:
        out["fold" + field.title() + "Equal"] = summary["fold"][field]
    out["foldAllEqual"] = all(summary["fold"].values())
    out["foldAfterEqual"] = all(vs["fold"]["after"][k] == 0 for k in ("fixed", "lost"))
    out["foldAllAnswersEqual"] = all(
        summary["fold"][k] for k in ("base", "early", "bits", "action")
    )
    for key in ("stop", "source", "A", "B"):
        out["used" + key.capitalize()] = own["actions"][key] > 0
    out["policyUtilityAll"] = all(out["policyUtilityBetter_" + k] for k in POLICIES)
    out["utilityAtLeastEarly"] = out["utilityAtLeastEarly_internal"]
    out["mainPass"] = all(out[m + "All"] for m in GATES) and out["utilityAtLeastEarly"]
    if len(out) != FLAG_COUNT or any(type(x) is not bool for x in out.values()):
        raise ArithmeticError("Invalid Boolean schema")
    return out
