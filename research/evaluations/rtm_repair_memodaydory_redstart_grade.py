"""REDSTART. Assess source-conditioned reads and alternatives on paired temperatures."""

import rtm_repair_memodaydory_eider_grade as e
import rtm_repair_memodaydory_redhead_grade as rh
from rtm_repair_memodaydory_dowitcher_grade import (
    _augment,
    _direction,
    _label,
    _minimal,
)
from rtm_repair_memodaydory_pochard_grade import _observations

DIRECT = (
    "finish",
    "tri",
    "context",
    "isolated",
    "position",
    "masked",
    "adaptive0",
    "hybrid",
    "emb",
    "l0",
    "l2",
    "l4",
    "lin4",
    "plain",
    "fullPlain",
    "independent",
    "dependent",
    "fold",
    "fullFold",
    "fixed",
    "value",
    "output",
    "retrain",
    "group",
    "allGroup",
    "allSmall",
)
POLICIES = (
    "plain",
    "fullPlain",
    "independent",
    "dependent",
    "context",
    "hybrid",
    "finish",
    "stop",
    "alwaysS",
)
ASK_ONLY = (
    "wordPrior",
    "wordPaired",
    "wordStop",
    "wordSource",
    "isolated",
    "position",
    "masked",
    "hybrid",
)
ARMS = (
    "internal",
    "full",
    *DIRECT,
    "offNext",
    "opposite",
    "removed",
    "fullOpposite",
    "hidden",
    "nativeSwap",
    "uncut",
    "stop",
    "alwaysS",
    "wordPrior",
    "wordPaired",
    "wordStop",
    "wordSource",
)
REQUIRED = {
    "internal": (*DIRECT, "offNext", "opposite"),
    "full": (*DIRECT, "removed", "fullOpposite"),
}
RIVALS = {
    side: (
        *names,
        "hidden",
        "nativeSwap",
        "uncut",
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
    + 4 * len(ASK_ONLY) * (1 + len(WEAK))
    + len(FIELDS)
    + 2
    + len(POLICIES) * (4 + len(WEAK) * 4)
)


def _validate_predictions(predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Unexpected REDSTART arms")
    for name in ARMS:
        p = predictions[name]
        rh._validate_table(name, p)
    for arm, parent in (
        ("offNext", "internal"),
        ("removed", "full"),
        ("hidden", "internal"),
        ("nativeSwap", "full"),
    ):
        if predictions[arm]["action"] != predictions[parent]["action"]:
            raise ValueError("Unmatched locked observations")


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
    # are separate device checks. Both candidates must beat their own controls.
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
    for rival in ASK_ONLY:
        for level in ("all", *WEAK):
            left, right = (arms[k]["panels"][level] for k in ("context", rival))
            _direction(
                out,
                "fixedReaderHits",
                level + "_" + rival,
                left["after"] - right["after"],
            )
            _direction(
                out,
                "fixedReaderNet",
                level + "_" + rival,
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
        or FLAG_COUNT >= 4400
        or any(type(v) is not bool for v in out.values())
    ):
        raise ArithmeticError("REDSTART Boolean schema mismatch")
    return out
