"""GOLDENEYE. Two wordings of the same physical interventions.

Keep counts and paired changes on the device. Each arm spends at most one
inspection and observes only the reply to its own action. Removing a
situation removes both languages, both modes and both wordings together.
"""

from collections import Counter, defaultdict

from rtm_repair_memodaydory_pochard_grade import (
    RELATION,
    _both,
    _check,
    _compare,
    _delta,
    _observations,
)

ARMS = (
    "internal",
    "emb",
    "linear",
    "linWrite",
    "l0",
    "l2",
    "l4",
    "direct0",
    "direct2",
    "output",
    "written",
    "mlp",
    "removed",
    "opposite",
    "full",
    "fold",
    "reference",
    "stop",
    "alwaysS",
    "alwaysBest",
    "noSource",
    "ungated",
    "positive",
)
ARCHITECTURES = ARMS[1:15]
POLICIES = ARMS[16:]
WORDINGS = ("familiar", "unseen")
PANEL_ROWS = 256
STAGES = ("base", "early", "post", "after")
GATES = ("after", *WORDINGS, "pairs", "modePairs", "wordingPairs", "leave", "leaveTool")
METRICS = (*STAGES[:3], *GATES)
FIELDS = {
    "base": (),
    "early": (2,),
    "action": (2,),
    "post": (2, 2),
    "bits": (2, 2),
    "route": (2, 2),
}
ALLOWED = {
    "stop": (0,),
    "alwaysS": (1,),
    "alwaysBest": (1, 2, 3),
    "noSource": (0, 2, 3),
}
PANELS = ("all", *WORDINGS, *RELATION.values())
WEAK = ("weak", "weakPositive", "weakNegative")
COMPARATORS = ("reference", "noSource", "ungated", "stop", "alwaysS")
CONTRASTS = {
    "linWriteMinusLinear": ("linWrite", "linear"),
    "internalMinusEmb": ("internal", "emb"),
    "embMinusLinear": ("emb", "linear"),
    "internalMinusLinWrite": ("internal", "linWrite"),
}
EFFECTS = {
    "passive": ("early", "base"),
    "inspection": ("post", "early"),
    "computation": ("after", "post"),
    "active": ("after", "early"),
}
FLAG_COUNT = (
    len(METRICS) * (len(ARCHITECTURES) + 1)
    + 3 * (len(WORDINGS) + 1) * (len(CONTRASTS) + 1)
    + len(PANELS) * (5 + 8 * 3)
    + 6 * len(WEAK) * len(COMPARATORS)
    + 8 * len(POLICIES)
    + len(FIELDS)
    + 2
    + 4
    + 3
)


def _validate_table(name, p):
    if set(p) != set(FIELDS):
        raise ValueError("Unexpected decision fields")
    for key, tail in FIELDS.items():
        _check(
            p[key], (2 * PANEL_ROWS, 2, *tail), 4 if key in ("action", "route") else 2
        )
    for i, row in enumerate(p["action"]):
        for m, policy in enumerate(row):
            for z, action in enumerate(policy):
                if action not in ALLOWED.get(name, range(4)):
                    raise ValueError("Invalid action for fixed inspection policy")
                if action == 0:
                    for field in ("post", "bits", "route"):
                        first, second = p[field][i][m][z]
                        if first != second:
                            raise ValueError("Unrequested signal changes a decision")


def _validate_predictions(predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Unexpected GOLDENEYE arms")
    for name in ARMS:
        _validate_table(name, predictions[name])


def _read(case, p):
    i, m = case.row, case.mode
    passive = case.signal[0]
    action = p["action"][i][m][passive]
    reply = case.signal[action] if action else 0
    return (
        p["base"][i][m],
        p["early"][i][m][passive],
        p["post"][i][m][passive][reply],
        p["bits"][i][m][passive][reply],
        action,
        p["route"][i][m][passive][reply],
    )


def _links(cases):
    situations, languages, modes, wordings = (defaultdict(list) for _ in range(4))
    for i, c in enumerate(cases):
        panel, row = divmod(c.row, PANEL_ROWS)
        key = c.meta[:4]
        situations[key].append(i)
        languages[key, c.mode, panel].append(i)
        modes[panel, row].append(i)
        wordings[row, c.mode].append(i)
    if len(cases) != 4 * PANEL_ROWS or any(
        len(ids) != size
        for grouping, size in (
            (situations, 8),
            (languages, 2),
            (modes, 2),
            (wordings, 2),
        )
        for ids in grouping.values()
    ):
        raise ValueError("Incomplete situation or unmatched pair")
    return situations, languages, modes, wordings


def _groups(cases, values):
    groups = defaultdict(lambda: defaultdict(list))
    for i, (c, row) in enumerate(zip(cases, values, strict=True)):
        tool, _, _, finish, ko, order, bg, neg = c.meta
        s, a, b = c.changed
        action, route = row[-2:]
        wording = WORDINGS[c.row // PANEL_ROWS]
        levels = {
            "tool": tool,
            "ko": ko,
            "order": order,
            "background": bg,
            "negated": neg,
            "edit": finish,
            "force": int(finish >= 2),
            "switch": c.switch,
            "sourceValid": s,
            "commandValid": a | b,
            "aValid": a,
            "bValid": b,
            "ask": action,
            "route": route,
            "chosenValid": c.changed[action - 1] if action else "none",
            "switchSource": f"{c.switch}/{s}",
            "mode": c.mode,
            "relation": c.relation,
            "wording": wording,
            "wordingRelation": f"{wording}/{c.relation}",
            "passive": c.signal[0],
            "response": f"{action}/{c.signal[action]}" if action else "none",
        }
        for field, level in levels.items():
            groups[field][str(level)].append(i)
    return groups


def _panel(scores, values, ids):
    types = Counter(values[i][-2] for i in ids)
    routes = Counter(values[i][-1] for i in ids)
    calls = len(ids) - types[0]
    hits = {stage: sum(scores[stage][i] for i in ids) for stage in STAGES}
    utility = {
        stage: 64 * n - (calls if stage in ("post", "after") else 0)
        for stage, n in hits.items()
    }
    effects = {}
    for name, (left, right) in EFFECTS.items():
        effects[name] = {
            **_delta(scores[left], scores[right], ids),
            "utilityChange64": utility[left] - utility[right],
        }
    return {
        **hits,
        "size": len(ids),
        "calls": calls,
        "actions": {k: types[j] for j, k in enumerate(("stop", "source", "A", "B"))},
        "routes": {str(j): routes[j] for j in range(4)},
        "skip": types[0],
        "source": types[1],
        "command": types[2] + types[3],
        "deep": len(ids) - routes[0],
        "utility64": utility,
        "changes": effects,
    }


def _arm(cases, p, links):
    values = [_read(c, p) for c in cases]
    scores = {
        stage: [c.target == v[j] for c, v in zip(cases, values, strict=True)]
        for j, stage in enumerate(STAGES)
    }
    groups = _groups(cases, values)
    levels = {
        "all": range(len(cases)),
        "weak": [i for i, c in enumerate(cases) if c.relation in WEAK[1:]],
        **{k: groups["relation"].get(k, ()) for k in RELATION.values()},
        **groups["wording"],
        **groups["wordingRelation"],
    }
    panels = {k: _panel(scores, values, ids) for k, ids in levels.items()}
    result = {**panels["all"], "panels": panels}
    for label in WORDINGS:
        result[label] = panels[label]["after"]
    situations, *paired = links
    for metric, subset in zip(
        ("pairs", "modePairs", "wordingPairs"), paired, strict=True
    ):
        pair_hits = _both(scores, subset)
        result[metric + "ByStage"] = pair_hits
        result[metric] = pair_hits["after"]
    for cause, (left, right) in EFFECTS.items():
        result[cause + "Change"] = _compare(
            scores[left], scores[right], groups, situations
        )
    return result, scores, groups


def _factorial(arms, level):
    hits = {name: arm["panels"][level]["after"] for name, arm in arms.items()}
    out = {k: hits[a] - hits[b] for k, (a, b) in CONTRASTS.items()}
    out["interaction"] = out["internalMinusEmb"] - out["linWriteMinusLinear"]
    return out


def grade(targets, probes, predictions):
    """Only the common row order is shared. Each wording makes its own decisions."""
    _validate_predictions(predictions)
    original = _observations(targets, probes)
    cases = original + [c._replace(row=c.row + PANEL_ROWS) for c in original]
    links = _links(cases)
    arms, vs = {}, {}
    for name in ARMS:
        arms[name], scores, groups = _arm(cases, predictions[name], links)
        if name == "internal":
            ref, reference = scores, groups
        else:
            # For choice-dependent strata both arms use internal's partition.
            vs[name] = {
                k: _compare(ref[k], scores[k], reference, links[0]) for k in STAGES
            }
    return {
        "situations": len(links[0]),
        "questions": len(cases),
        "pairs": len(links[1]),
        "modePairs": len(links[2]),
        "wordingPairs": len(links[3]),
        "arms": arms,
        "vs": vs,
        "factorial": {level: _factorial(arms, level) for level in ("all", *WORDINGS)},
        "fold": {
            k: predictions["internal"][k] == predictions["fold"][k] for k in FIELDS
        },
    }


def _sign(out, label, level, value):
    out[label + "Better_" + level] = value > 0
    out[label + "Equal_" + level] = value == 0
    out[label + "Worse_" + level] = value < 0


def flags(summary):
    """Only fixed, pooled comparisons leave the private grader."""
    arms, vs = summary["arms"], summary["vs"]
    own = arms["internal"]
    out = {}
    for metric in METRICS:
        for name in ARCHITECTURES:
            if metric in ("leave", "leaveTool"):
                win = vs[name]["after"][metric + "Min"] > 0
            else:
                win = own[metric] > arms[name][metric]
            out[metric + "Better_" + name] = win
        out[metric + "All"] = all(out[metric + "Better_" + k] for k in ARCHITECTURES)
    for level in ("all", *WORDINGS):
        for contrast, value in summary["factorial"][level].items():
            _sign(out, contrast, level, value)
    for level in PANELS:
        panel = own["panels"][level]
        out["present_" + level] = panel["size"] > 0
        for k in ("source", "command", "skip", "deep"):
            out["used" + k.title() + "_" + level] = panel[k] > 0
        for name in ("inspection", "computation", "active"):
            change = panel["changes"][name]
            _sign(out, name, level, change["net"])
            _sign(out, name + "Utility", level, change["utilityChange64"])
            out[name + "Fixed_" + level] = change["fixed"] > 0
            out[name + "Lost_" + level] = change["lost"] > 0
    for level in WEAK:
        panel = own["panels"][level]
        for name in COMPARATORS:
            other = arms[name]["panels"][level]
            suffix = level + "_" + name
            _sign(out, "weakHits", suffix, panel["after"] - other["after"])
            _sign(
                out,
                "weakUtility",
                suffix,
                panel["utility64"]["after"] - other["utility64"]["after"],
            )
    for name in POLICIES:
        other = arms[name]
        for k in ("after", "pairs", "modePairs", "wordingPairs"):
            out["policy" + k[0].upper() + k[1:] + "Better_" + name] = own[k] > other[k]
        delta = own["utility64"]["after"] - other["utility64"]["after"]
        _sign(out, "policyUtility", name, delta)
        out["policyFewerCalls_" + name] = own["calls"] < other["calls"]
    for field in FIELDS:
        out["fold" + field.title() + "Equal"] = summary["fold"][field]
    out["foldAllEqual"] = all(summary["fold"].values())
    out["foldAfterEqual"] = all(vs["fold"]["after"][k] == 0 for k in ("fixed", "lost"))
    for k in ("stop", "source", "A", "B"):
        out["used" + k.capitalize()] = own["actions"][k] > 0
    out["utilityAtLeastEarly"] = own["utility64"]["after"] >= own["utility64"]["early"]
    out["policyUtilityAll"] = all(out["policyUtilityBetter_" + k] for k in POLICIES)
    # Actual state and revision gates are checked separately by the worker.
    out["mainPass"] = all(out[k + "All"] for k in GATES) and out["utilityAtLeastEarly"]
    if (
        len(out) != FLAG_COUNT
        or FLAG_COUNT > 700
        or any(type(v) is not bool for v in out.values())
    ):
        raise ArithmeticError("Boolean comparison schema mismatch")
    return out
