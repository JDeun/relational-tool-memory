"""EIDER. Matched comparisons under a shared late-reading inspection policy.

The eager text baseline buys its own observation. All other structural
comparisons agree on every possible pre-computation decision. A wording,
language or mode is never split from the underlying situation when leaving
one out. Only the fixed Boolean verdict is eligible to leave the device.
"""

from collections import defaultdict

import rtm_repair_memodaydory_redhead_grade as rh
from rtm_repair_memodaydory_pochard_grade import _compare, _delta, _observations

ARMS = (
    "internal",
    "full",
    "direct",
    "end",
    "lex",
    "position",
    "emb",
    "linear",
    "l0",
    "l2",
    "l4",
    "lin0",
    "lin2",
    "lin4",
    "output",
    "single",
    "singleL2",
    "eager",
    "written",
    "removed",
    "opposite",
    "fullRemoved",
    "fullOpposite",
    "fold",
    "stop",
    "nominal",
    "alwaysS",
)
DIRECT = ARMS[2:18]
POLICIES = ARMS[24:]
ARCHITECTURES = (*DIRECT, "removed", "opposite")
REQUIRED = {"internal": ARCHITECTURES, "full": (*DIRECT, "fullRemoved", "fullOpposite")}
RIVALS = {
    "internal": (*ARCHITECTURES, "written", "full"),
    "full": (*REQUIRED["full"], "written", "internal"),
}
WORDINGS = rh.WORDINGS
FIELDS = rh.FIELDS
GATES = rh.GATES
STAGES = rh.STAGES
GRAMMARS = ("keyword", "scope", "endingKeyword", "endingScope")
LEVELS = ("after", *WORDINGS, *GRAMMARS)
JOINT = ("pairs", "modePairs", "wordingPairs")
CHECKS = (*GATES, "endingLeaveTool")
METRICS = (*LEVELS, *JOINT, "leave", "leaveTool", "endingLeaveTool")
WEAK = rh.WEAK
FLAG_COUNT = (
    sum(map(len, RIVALS.values())) * (2 * len(METRICS) + 4)
    + len(RIVALS) * (len(CHECKS) + 2 + 4 + len(WEAK) * 8)
    + (1 + len(WORDINGS)) * len(DIRECT)
    + len(FIELDS)
    + 2
    + len(POLICIES) * (4 + len(WEAK) * 4)
)


def _validate_predictions(predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Unexpected EIDER arms")
    for name in ARMS:
        p = predictions[name]
        rh._validate_table(name, p)
        if name != "eager" and any(
            a > 1 for row in p["action"] for pair in row for a in pair
        ):
            raise ValueError("Only the eager arm can inspect a command")
        if name in ARMS[:23] and name != "eager":
            for field in ("base", "early", "action", "post"):
                if p[field] != predictions["internal"][field]:
                    raise ValueError("Mismatched common inspection")


def _partitions(cases):
    strata = {key: [] for key in LEVELS}
    ending_tools = defaultdict(list)
    for i, case in enumerate(cases):
        wording = WORDINGS[case.row // rh.PANEL_ROWS]
        tool = case.meta[0]
        family = "keyword" if tool < 4 else "scope"
        strata["after"].append(i)
        strata[family].append(i)
        strata[wording].append(i)
        if wording == "ending":
            strata["ending" + family.title()].append(i)
            ending_tools[tool].append(i)
    return strata, ending_tools


def _joint(bits, groups):
    return [all(bits[j] for j in ids) for ids in groups.values()]


def _versus(left, right, groups, links, strata, ending_tools):
    # Include the breakdown by actual action of the candidate, even
    # against eager, whose answer may use a different observation.
    out = {k: _compare(left[k], right[k], groups, links[0]) for k in STAGES}
    a, b = left["after"], right["after"]
    panel = {key: _delta(a, b, ids) for key, ids in strata.items()}
    for label, subset in zip(JOINT, links[1:], strict=True):
        panel[label] = _delta(_joint(a, subset), _joint(b, subset), range(len(subset)))
    out["matched"] = panel
    by_tool = {str(t): _delta(a, b, ids) for t, ids in ending_tools.items()}
    out["endingByTool"] = by_tool
    out["endingLeaveToolMin"] = panel["ending"]["net"] - max(
        item["net"] for item in by_tool.values()
    )
    return out


def grade(targets, probes, predictions):
    """All fixed/lost counts and matched effect sizes are device-only."""
    _validate_predictions(predictions)
    base = _observations(targets, probes)
    cases = [
        case._replace(row=case.row + panel * rh.PANEL_ROWS)
        for panel in range(len(WORDINGS))
        for case in base
    ]
    links = rh._links(cases)
    strata, ending_tools = _partitions(cases)
    arms = {}
    scores = {}
    groups = {}
    for name in ARMS:
        arm, score, levels = rh._arm(cases, predictions[name], links)
        arms[name] = arm
        scores[name] = score
        if name in RIVALS:
            groups[name] = levels
        for key in GRAMMARS:
            arm[key] = sum(score["after"][i] for i in strata[key])
    out = {
        "situations": len(links[0]),
        "questions": len(cases),
        "arms": arms,
        "fold": {
            k: predictions["internal"][k] == predictions["fold"][k] for k in FIELDS
        },
        "bestDirect": {},
    }
    for metric, subset in zip(JOINT, links[1:], strict=True):
        out[metric] = len(subset)
    for level in ("all", *WORDINGS):
        key = "after" if level == "all" else level
        best = max(arms[k][key] for k in DIRECT)
        out["bestDirect"][level] = [k for k in DIRECT if arms[k][key] == best]
    for side, key in (("internal", "vs"), ("full", "fullVs")):
        out[key] = {}
        for name in ARMS:
            if name == side:
                continue
            item = _versus(
                scores[side], scores[name], groups[side], links, strata, ending_tools
            )
            for level, delta in item["matched"].items():
                if arms[side][level] - arms[name][level] != delta["net"]:
                    raise ArithmeticError("Paired and marginal effects disagree")
            out[key][name] = item
    return out


def _label(side, name):
    return name if side == "internal" else "full" + name[:1].upper() + name[1:]


def _direction(out, stem, key, value):
    out[stem + "Better_" + key] = value > 0
    out[stem + "Equal_" + key] = value == 0


def _candidate(out, arms, vs, side):
    own = arms[side]

    def name(stem):
        return _label(side, stem)

    for rival in RIVALS[side]:
        delta = vs[rival]
        for metric in METRICS:
            if metric == "endingLeaveTool":
                change = delta["endingLeaveToolMin"]
            elif metric in ("leave", "leaveTool"):
                change = delta["after"][metric + "Min"]
            else:
                change = delta["matched"][metric]["net"]
            _direction(out, name(metric), rival, change)
        for metric in ("after", "ending"):
            for kind in ("fixed", "lost"):
                out[name(metric) + kind.title() + "_" + rival] = (
                    delta["matched"][metric][kind] > 0
                )
    for metric in CHECKS:
        out[name(metric) + "All"] = all(
            out[name(metric) + "Better_" + k] for k in REQUIRED[side]
        )
    for key in ("source", "skip", "write", "direct"):
        out[name("used" + key.title())] = own[key] > 0
    for level in WEAK:
        panel = own["panels"][level]
        out[name("usedSource") + "_" + level] = panel["source"] > 0
        out[name("usedWrite") + "_" + level] = panel["write"] > 0
        for effect in ("inspection", "computation"):
            _direction(out, name(effect), level, panel["changes"][effect]["net"])
        _direction(
            out,
            name("activeUtility"),
            level,
            panel["changes"]["active"]["utilityChange64"],
        )
    out[name("utilityAtLeastEarly")] = (
        own["utility64"]["after"] >= own["utility64"]["early"]
    )
    # Preregistered accuracy only. Actual writing and successful restoration
    # are separate device checks. Full is a diagnostic, never a substitute.
    out["mainPass" if side == "internal" else "fullPass"] = all(
        out[name(k) + "All"] for k in GATES
    )


def flags(summary):
    out = {}
    arms = summary["arms"]
    own = arms["internal"]
    _candidate(out, arms, summary["vs"], "internal")
    _candidate(out, arms, summary["fullVs"], "full")
    for level in ("all", *WORDINGS):
        for name in DIRECT:
            out["bestDirect_" + level + "_" + name] = (
                name in summary["bestDirect"][level]
            )
    for name in POLICIES:
        other = arms[name]
        for level in ("all", *WEAK):
            left, right = own["panels"][level], other["panels"][level]
            suffix = level + "_" + name
            _direction(out, "policyHits", suffix, left["after"] - right["after"])
            _direction(
                out,
                "policyUtility",
                suffix,
                left["utility64"]["after"] - right["utility64"]["after"],
            )
    for field, value in summary["fold"].items():
        out["fold" + field.title() + "Equal"] = value
    out["foldAllEqual"] = all(summary["fold"].values())
    out["foldAfterEqual"] = all(
        summary["vs"]["fold"]["after"][k] == 0 for k in ("fixed", "lost")
    )
    if (
        len(out) != FLAG_COUNT
        or FLAG_COUNT >= 1600
        or any(type(v) is not bool for v in out.values())
    ):
        raise ArithmeticError("EIDER Boolean schema mismatch")
    return out
