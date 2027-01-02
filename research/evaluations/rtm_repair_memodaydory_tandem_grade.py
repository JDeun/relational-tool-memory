"""TANDEM. Private matched comparisons with a fixed public hypothesis list."""

from collections import Counter, defaultdict
from typing import NamedTuple

ARMS = (
    "internal",
    "emb",
    "l0",
    "l2",
    "l4",
    "embBit",
    "l0Bit",
    "l2Bit",
    "l4Bit",
    "unweighted",
    "product",
    "output",
    "removed",
    "opposite",
    "fold",
    "independent",
    "robust",
    "driftOnly",
)
ARCHITECTURES = ARMS[1:-3]
POLICIES = ARMS[-3:]
METRICS = (
    "history",
    "pre",
    "after",
    "pairs",
    "leave",
    "leaveTool",
    "flipPairs",
    "holdPairs",
)
GROUPS = ("ko", "tool", "force", "edit", "order", "negated", "ask", "background")
STAGES = ("history", "pre", "first", "always", "after")
CONTROLS = ("pre", "first", "always")
ROWS = 256


class Case(NamedTuple):
    row: int
    mode: int
    history: int
    actual: int
    first: int
    always: int
    adaptive: int
    calls: int


class Layout(NamedTuple):
    cases: list
    situations: dict
    languages: dict
    modes: dict
    groups: dict


def _bit(x):
    return type(x) is int and x in (0, 1)


def _matrix(matrix, width=None):
    if len(matrix) != ROWS or any(len(row) != 2 for row in matrix):
        raise ValueError("Expected two modes per row")
    for row in matrix:
        for cell in row:
            if width is None:
                valid = _bit(cell)
            else:
                valid = len(cell) == width and all(map(_bit, cell))
            if not valid:
                raise ValueError("Invalid binary entry or table width")
    return matrix


def _check_modes(modes):
    if len(modes) != 8:
        raise ValueError("Expected eight tools")
    traits = set()
    for tool in modes:
        if len(tool) != 2 or any(len(m) != 4 or not all(map(_bit, m)) for m in tool):
            raise ValueError("Expected two policies per tool")
        left, right = tool
        if left[0] == right[0] or left[1:] != right[1:]:
            raise ValueError("Expected opposite sources and shared tool traits")
        traits.add(tuple(left[1:]))
    if len(traits) != 8:
        raise ValueError("Unbalanced polarity, drift or copying")


def _read(table, signal):
    """Use only the committed branch of the adaptive table.

    The two counterfactual arms can inspect the full signals after commitment.
    The adaptive arm is checked on *both* potential values of any skipped bit.
    """
    if not table[0]:
        if len(set(table[9:])) != 1:
            raise ValueError("Unobserved first or second signal affects answer")
        # The fitted semantic-error policy may invert the predicted bit
        # even when requesting no observation. Ignore both potential signals.
        adaptive, calls = table[9], 0
    else:
        for k in (0, 1):
            idx = 9 + 2 * k
            if not table[1 + k] and table[idx] != table[idx + 1]:
                raise ValueError("Adaptive choice depends on unrequested second signal")
        z = signal[0]
        second = table[1 + z]
        adaptive = table[9 + 2 * z + (signal[1] if second else 0)]
        calls = 1 + second
    first = table[3 + signal[0]]
    always = table[5 + 2 * signal[0] + signal[1]]
    return first, always, adaptive, calls


def _history(a, b, c, role, sign):
    selected = (a, b)[role]
    return (selected, 1 - selected, 0, 1)[c] ^ sign


def _layout(targets, probes, policy):
    meta, modes = targets["meta"], targets["modes"]
    actual, signals = _matrix(targets["actual"]), _matrix(probes["signal"], 2)
    _check_modes(modes)
    if len(meta) != ROWS:
        raise ValueError("Unexpected metadata shape")
    cases = []
    situations, languages, roles = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(dict),
    )
    groups = {name: defaultdict(list) for name in (*GROUPS, "change", "copied")}
    seen, shared = set(), {}
    drift, errors, second_errors = Counter(), Counter(), Counter()
    for i, row in enumerate(meta):
        if len(row) != 8 or any(type(v) is not int or v < 0 for v in row):
            raise ValueError("Unexpected metadata")
        t, a, b, c, ko, order, background, negated = row
        situation = t, a, b, c
        if (
            t >= 8
            or c >= 4
            or not all(map(_bit, (a, b, ko, order, background, negated)))
            or (situation, ko) in seen
        ):
            raise ValueError("Duplicate or invalid situation")
        seen.add((situation, ko))
        for m, (role, sign, _, copied) in enumerate(modes[t]):
            key = t, m
            table = policy[i][m]
            pair = situation, m
            y, z = actual[i][m], signals[i][m]
            if shared.setdefault(pair, (y, z)) != (y, z):
                raise ValueError("Translations must share the same observations")
            first, always, adaptive, calls = _read(table, z)
            history = _history(a, b, c, role, sign)
            if not ko:
                d = history ^ y
                drift[key] += d
                errors[key] += d ^ z[0]
                second_errors[key] += d ^ z[1]
            j = len(cases)
            cases.append(Case(i, m, history, y, first, always, adaptive, calls))
            situations[situation].append(j)
            languages[pair].append(j)
            roles[i][role] = j
            for name, level in (
                ("ko", ko),
                ("tool", t),
                ("force", int(c >= 2)),
                ("edit", c),
                ("order", order),
                ("negated", negated),
                ("ask", calls),
                ("background", background),
                ("copied", copied),
                ("change", "flip" if a != b and c < 2 else "hold"),
            ):
                groups[name][str(level)].append(j)
    for t, tool in enumerate(modes):
        for m, (_, _, weak, copied) in enumerate(tool):
            # The second signal mixes copied and fresh errors. Its realized
            # error count need not equal the number of fresh errors.
            if drift[t, m] != (6 if weak else 1) or errors[t, m] != 4:
                raise ValueError("Unexpected drift or first error count")
            if not copied and second_errors[t, m] != 2:
                raise ValueError("Unexpected fresh signal error count")
    if len(situations) != 128 or any(len(v) != 4 for v in situations.values()):
        raise ValueError("Unmatched situations")
    if len(languages) != 256 or any(len(v) != 2 for v in languages.values()):
        raise ValueError("Unmatched translations")
    return Layout(cases, situations, languages, roles, groups)


def _judge(case, bit):
    return (
        bit == case.history,
        bit == case.actual,
        bit ^ case.first == case.actual,
        bit ^ case.always == case.actual,
        bit ^ case.adaptive == case.actual,
    )


def _delta(left, right, indices):
    fixed = lost = 0
    for i in indices:
        fixed += left[i] and not right[i]
        lost += right[i] and not left[i]
    return {"fixed": fixed, "lost": lost, "net": fixed - lost}


def _compare(left, right, situations, groups):
    d = _delta(left, right, range(len(left)))
    d["groups"] = {
        name: {level: _delta(left, right, idx) for level, idx in levels.items()}
        for name, levels in groups.items()
    }
    d["leaveMin"] = d["net"] - max(
        _delta(left, right, idx)["net"] for idx in situations.values()
    )
    d["leaveToolMin"] = d["net"] - max(
        row["net"] for row in d["groups"]["tool"].values()
    )
    return d


def _paired(layout, bits):
    # The A and B predictions are already committed. No answer is used
    # to construct the other. A-to-B fixes use B as the target throughout.
    mode = {
        name: {
            "pairs": 0,
            "changed": 0,
            "matched": 0,
            "bothCorrect": 0,
            "bothWrong": 0,
            "fixedForB": 0,
            "lostForB": 0,
        }
        for name in ("flip", "hold")
    }
    for roles in layout.modes.values():
        i, j = roles[0], roles[1]
        x, y = layout.cases[i].history, layout.cases[j].history
        a, b = bits[i], bits[j]
        cell = mode["flip" if x != y else "hold"]
        cell["pairs"] += 1
        cell["changed"] += a != b
        cell["matched"] += (a != b) == (x != y)
        cell["bothCorrect"] += a == x and b == y
        cell["bothWrong"] += a != x and b != y
        cell["fixedForB"] += a != y and b == y
        cell["lostForB"] += a == y and b != y
    return mode


def _arm(layout, pred):
    bits = [pred["bits"][c.row][c.mode] for c in layout.cases]
    rows = [_judge(c, bit) for c, bit in zip(layout.cases, bits, strict=True)]
    scores = {name: [row[j] for row in rows] for j, name in enumerate(STAGES)}
    mode = _paired(layout, bits)
    pair_hits = {
        name: sum(v[i] and v[j] for i, j in layout.languages.values())
        for name, v in scores.items()
    }
    hits = {name: sum(v) for name, v in scores.items()}
    costs = _cost(layout)
    return {
        **hits,
        "pairs": pair_hits["after"],
        "pairHits": pair_hits,
        "cost": costs,
        "utility64": _utility(hits, pair_hits, costs),
        "flipPairs": mode["flip"]["bothCorrect"],
        "holdPairs": mode["hold"]["bothCorrect"],
        "mode": mode,
        "probeChange": {
            k: _delta(scores["after"], scores[k], range(len(bits))) for k in CONTROLS
        },
    }, scores


def _cost(layout):
    # A shared measurement serves both translations. Their policies may
    # choose different reading depths. A second reading includes the first.
    requests = [case.calls for case in layout.cases]
    shared = [max(requests[i], requests[j]) for i, j in layout.languages.values()]
    out = {}
    for name, calls in (("requests", requests), ("shared", shared)):
        out[name] = {
            "pre": 0,
            "first": len(calls),
            "always": 2 * len(calls),
            "after": sum(calls),
            "asks": sum(k >= 1 for k in calls),
            "rechecks": sum(k == 2 for k in calls),
        }
    return out


def _utility(hits, pairs, costs):
    # The shared counterfactual keeps the request score fixed to expose the
    # effect of sharing alone. The pairs metric rewards only joint successes.
    return {
        unit: {
            stage: 64 * reward[stage] - calls[stage] for stage in (*CONTROLS, "after")
        }
        for unit, reward, calls in (
            ("requests", hits, costs["requests"]),
            ("shared", hits, costs["shared"]),
            ("pairs", pairs, costs["shared"]),
        )
    }


def _validate_predictions(predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Unexpected TANDEM arms")
    base = predictions["internal"]
    for name, pred in predictions.items():
        _matrix(pred["bits"])
        _matrix(pred["policy"], 13)
        if name in POLICIES:
            if pred["bits"] != base["bits"]:
                raise ValueError("A policy control changed the base prediction")
        elif pred["policy"] != base["policy"]:
            raise ValueError("An architecture changed the common policy")


def grade(targets, probes, predictions):
    _validate_predictions(predictions)
    layout = _layout(targets, probes, predictions["internal"]["policy"])
    arms, scores = {}, {}
    for name in ARMS:
        pred = predictions[name]
        arm_layout = (
            _layout(targets, probes, pred["policy"]) if name in POLICIES else layout
        )
        arms[name], scores[name] = _arm(arm_layout, pred)
    # Use the same internal request groups on both sides of each contrast.
    # Costs and utilities are always computed with each arm's actual policy.
    return {
        "situations": len(layout.situations),
        "questions": len(layout.cases),
        "pairs": len(layout.languages),
        "cost": arms["internal"]["cost"],
        "arms": arms,
        "vs": {
            name: {
                stage: _compare(
                    scores["internal"][stage],
                    scores[name][stage],
                    layout.situations,
                    layout.groups,
                )
                for stage in STAGES
            }
            for name in ARMS[1:]
        },
    }


def flags(summary):
    """Return only preregistered aggregate hypotheses with fixed names."""
    arms, vs = summary["arms"], summary["vs"]
    internal = arms["internal"]
    out = {}
    for metric in METRICS:
        for name in ARCHITECTURES:
            out[metric + "Better_" + name] = (
                vs[name]["after"][metric + "Min"] > 0
                if metric in ("leave", "leaveTool")
                else internal[metric] > arms[name][metric]
            )
        out[metric + "All"] = all(
            out[metric + "Better_" + name] for name in ARCHITECTURES
        )
    out["mainPass"] = all(
        out[m + "All"]
        for m in ("after", "pairs", "leave", "leaveTool", "flipPairs", "holdPairs")
    )
    for kind in ("flip", "hold"):
        cell = internal["mode"][kind]
        prefix = "mode" + kind.title()
        out[prefix + "All"] = cell["matched"] == cell["pairs"]
        out[prefix + "BothAll"] = cell["bothCorrect"] == cell["pairs"]
        out[prefix + "NetForB"] = cell["fixedForB"] > cell["lostForB"]
        for stage in ("history", "pre", "after"):
            change = vs["l0"][stage]["groups"]["change"][kind]
            prefix = "l0" + stage.title() + kind.title()
            for label, key in (
                ("Fixed", "fixed"),
                ("Lost", "lost"),
                ("Improved", "net"),
            ):
                out[prefix + label] = change[key] > 0
    for key in CONTROLS:
        change = internal["probeChange"][key]
        out["probeBetter_" + key] = change["net"] > 0
        out["probeAtLeast_" + key] = change["net"] >= 0
        out["probeFixed_" + key] = change["fixed"] > 0
        out["probeLost_" + key] = change["lost"] > 0
        out["l0ProbeBetter_" + key] = arms["l0"]["probeChange"][key]["net"] > 0
    cost = summary["cost"]["requests"]
    for key in ("first", "always"):
        out["fewerCalls_" + key] = cost["after"] < cost[key]
        out["noMoreCalls_" + key] = cost["after"] <= cost[key]
    out["askAny"] = cost["asks"] > 0
    out["secondAny"] = cost["rechecks"] > 0
    for group in GROUPS:
        out["afterNoLoss_" + group] = all(
            level["net"] >= 0
            for name in ARCHITECTURES
            for level in vs[name]["after"]["groups"][group].values()
        )
    for name in POLICIES:
        other = arms[name]
        out["policyAfterBetter_" + name] = internal["after"] > other["after"]
        out["policyFewerCalls_" + name] = (
            cost["after"] < other["cost"]["requests"]["after"]
        )
        out["policySharedFewerCalls_" + name] = (
            summary["cost"]["shared"]["after"] < other["cost"]["shared"]["after"]
        )
    for unit, tag in (("requests", ""), ("shared", "Shared"), ("pairs", "Pair")):
        own = internal["utility64"][unit]
        for name in POLICIES:
            out["policy" + tag + "UtilityBetter_" + name] = (
                own["after"] > arms[name]["utility64"][unit]["after"]
            )
        for stage in CONTROLS:
            out["probe" + tag + "UtilityBetter_" + stage] = own["after"] > own[stage]
    out["policyUtilityAll"] = all(
        out["policyUtilityBetter_" + name] for name in POLICIES
    )
    return out
