"""DOWITCHER. Match actual one-command counterfactuals and their shared errors.

A minimal comparison holds the other command, tool, finish, language,
mode and wording fixed. Its score is joint correctness on the two events.
Exclusions instead remove the whole underlying pair, including all its
wordings, languages and modes. Only the fixed Boolean verdict leaves the
device. No other event's answer enters a reader's decision.
"""

from collections import defaultdict

import rtm_repair_memodaydory_eider_grade as e
import rtm_repair_memodaydory_redhead_grade as rh
from rtm_repair_memodaydory_pochard_grade import _delta, _observations

ARMS = (
    "internal",
    "full",
    "eager",
    "lex",
    "tri",
    "emb",
    "linear",
    "position",
    "triple",
    "lowrank",
    "l0",
    "l2",
    "l4",
    "lin0",
    "lin2",
    "lin4",
    "output",
    "written",
    "removed",
    "opposite",
    "fullOpposite",
    "commands",
    "endingOnly",
    "early",
    "earlyDirect",
    "fold",
    "stop",
    "nominal",
    "alwaysS",
)
DIRECT = (*ARMS[2:17], "earlyDirect")
POLICIES = ARMS[26:]
ARCHITECTURES = (*DIRECT, "removed", "opposite")
REQUIRED = {"internal": ARCHITECTURES, "full": (*DIRECT, "removed", "fullOpposite")}
RIVALS = {
    side: (
        *names,
        "written",
        "commands",
        "endingOnly",
        "early",
        "full" if side == "internal" else "internal",
    )
    for side, names in REQUIRED.items()
}
WORDINGS = rh.WORDINGS
FIELDS = rh.FIELDS
GATES = (*rh.GATES, "minimalPairs", "leavePair")
STAGES = rh.STAGES
GRAMMARS = e.GRAMMARS
LEVELS = e.LEVELS
JOINT = e.JOINT
MINIMAL = ("minimalPairs", "minimalChanged", "minimalStable", "minimalMatched")
EXTRA = ("matchedChanged", "matchedStable", "sourceErrorDiffers")
CHECKS = (*GATES, "endingLeaveTool")
METRICS = (*e.METRICS, *MINIMAL, "leavePair")
WEAK = rh.WEAK
FLAG_COUNT = (
    sum(map(len, RIVALS.values())) * (2 * len(METRICS) + 4)
    + len(RIVALS) * (len(CHECKS) + 2 + 5 + len(WEAK) * 8)
    + (1 + len(WORDINGS)) * len(DIRECT)
    + len(FIELDS)
    + 2
    + len(POLICIES) * (4 + len(WEAK) * 4)
)


def _validate_predictions(predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Unexpected DOWITCHER arms")
    for name in ARMS:
        p = predictions[name]
        rh._validate_table(name, p)
        if name not in POLICIES:
            for key in ("base", "early", "action", "post"):
                if p[key] != predictions["internal"][key]:
                    raise ValueError("Mismatched common inspection")


def _minimal(cases):
    """Validate pairs by metadata, not by relying on the shuffled row order."""
    matched = defaultdict(list)
    blocks = defaultdict(list)
    for j, c in enumerate(cases):
        tool, a, b, finish, ko = c.meta[:5]
        key = (tool, (b, a)[tool % 2], finish)
        blocks[key].append(j)
        matched[key, ko, c.mode, c.row // rh.PANEL_ROWS].append(j)
    if any(len(ids) != 8 * len(WORDINGS) for ids in blocks.values()):
        raise ValueError("Incomplete underlying minimal pair")
    panels = {k: {} for k in (*MINIMAL, *EXTRA)}
    discord = defaultdict(int)
    expected = {}
    for key, ids in matched.items():
        if len(ids) != 2:
            raise ValueError("Unmatched minimal pair")
        (tool, _, _), ko, mode, wording = key
        left, right = (cases[i] for i in ids)
        j = tool % 2
        if (
            left.meta[1 + j] == right.meta[1 + j]
            or left.meta[5:] != right.meta[5:]
            or left.switch != right.switch
            or left.relation != right.relation
        ):
            raise ValueError("Mismatched minimal event or style")
        # Equal passive error and equal error in each command measurement.
        # Flipping a command also flips that command's observed value.
        if left.signal[0] != right.signal[0] or any(
            left.signal[2 + h] ^ right.signal[2 + h] != int(j == h) for h in (0, 1)
        ):
            raise ValueError("Mismatched passive or command measurement error")
        changed = left.target != right.target
        if any(c.changed[j + 1] != changed for c in (left, right)):
            raise ValueError("Minimal pair disagrees with actual intervention")
        same = left.signal[1] == right.signal[1]
        group = (tool, mode, ko, wording)
        expected[group] = int(left.relation in ("strongPositive", "strongNegative"))
        discord[group] += int(not same)
        panels["minimalPairs"][key] = ids
        panels["minimalChanged" if changed else "minimalStable"][key] = ids
        if same:
            panels["minimalMatched"][key] = ids
            panels["matchedChanged" if changed else "matchedStable"][key] = ids
        else:
            panels["sourceErrorDiffers"][key] = ids
    if dict(discord) != expected:
        raise ValueError("Incorrect number of unmatched inspection errors")
    return panels, blocks


def _augment(left, right, item, panels, blocks):
    for label, subset in panels.items():
        a, b = e._joint(left, subset), e._joint(right, subset)
        item["matched"][label] = _delta(a, b, range(len(subset)))
    item["leavePairMin"] = item["after"]["net"] - max(
        _delta(left, right, ids)["net"] for ids in blocks.values()
    )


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
    strata, ending_tools = e._partitions(cases)
    panels, blocks = _minimal(cases)
    arms = {}
    scores = {}
    groups = {}
    for name in ARMS:
        arm, score, levels = rh._arm(cases, predictions[name], links)
        arms[name] = arm
        for label, subset in panels.items():
            arm[label + "ByStage"] = {
                k: sum(e._joint(score[k], subset)) for k in STAGES
            }
            arm[label] = arm[label + "ByStage"]["after"]
        scores[name] = score
        if name in RIVALS:
            groups[name] = levels
        for key in GRAMMARS:
            arm[key] = sum(score["after"][i] for i in strata[key])
    out = {
        "situations": len(links[0]),
        "underlyingPairs": len(blocks),
        **{k: len(ids) for k, ids in panels.items()},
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
            item = e._versus(
                scores[side], scores[name], groups[side], links, strata, ending_tools
            )
            _augment(scores[side]["after"], scores[name]["after"], item, panels, blocks)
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
            if metric in ("endingLeaveTool", "leavePair"):
                change = delta[metric + "Min"]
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
    for key in ("source", "command", "skip", "write", "direct"):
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
        or FLAG_COUNT >= 2300
        or any(type(v) is not bool for v in out.values())
    ):
        raise ArithmeticError("DOWITCHER Boolean schema mismatch")
    return out
