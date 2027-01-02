"""DOVEKIE. Device-only matched scores and a fixed set of Boolean hypotheses.

The private summary keeps route-specific policies separate from a replay of
the committed internal policy. No route or policy is selected at grading.
Only flags() returns the Boolean hypotheses. Restoration is checked separately.
"""

import rtm_repair_memodaydory_tandem_grade as t

ARMS = (
    "internal",
    "emb",
    "l0",
    "l2",
    "l4",
    "mlp",
    "linear",
    "uniform",
    "late",
    "plain",
    "removed",
    "opposite",
    "l0Bit",
    "l0Soft",
    "fold",
    "independent",
    "robust",
    "driftOnly",
    "joint",
)
ARCHITECTURES = ARMS[1:-4]
POLICIES = ARMS[-4:]
FLAG_COUNT = 276
GATES = ("after", "pairs", "leave", "leaveTool", "flipPairs", "holdPairs")


def _validate_predictions(predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Unexpected DOVEKIE arms")
    for name in ARMS:
        pred = predictions[name]
        t._matrix(pred["bits"])
        t._matrix(pred["policy"], 13)
        if name in POLICIES and pred["bits"] != predictions["internal"]["bits"]:
            raise ValueError("A policy control changed the internal bits")


def grade(targets, probes, predictions):
    """Private aggregate scores. Never log this return value."""
    _validate_predictions(predictions)
    base = t._layout(targets, probes, predictions["internal"]["policy"])
    internal, reference = t._arm(base, predictions["internal"])
    arms = {"internal": internal}
    common = {"internal": internal}
    vs, shared_vs = {}, {}

    def contrast(other):
        # Use the same internal grouping on each side, including depth of
        # measurement. A route's own cost is computed on its own layout.
        return {
            s: t._compare(reference[s], other[s], base.situations, base.groups)
            for s in t.STAGES
        }

    for name in ARMS[1:]:
        pred = predictions[name]
        layout = t._layout(targets, probes, pred["policy"])
        arms[name], scores = t._arm(layout, pred)
        vs[name] = contrast(scores)
        if name in ARCHITECTURES:
            common[name], matched = t._arm(base, pred)
            shared_vs[name] = contrast(matched)
    return {
        "situations": len(base.situations),
        "questions": len(base.cases),
        "pairs": len(base.languages),
        "cost": internal["cost"],
        "arms": arms,
        "vs": vs,
        "commonArms": common,
        "commonVs": shared_vs,
    }


def _architecture_flags(out, summary):
    arms, vs = summary["arms"], summary["vs"]
    own = arms["internal"]
    for metric in t.METRICS:
        for name in ARCHITECTURES:
            out[metric + "Better_" + name] = (
                vs[name]["after"][metric + "Min"] > 0
                if metric in ("leave", "leaveTool")
                else own[metric] > arms[name][metric]
            )
        out[metric + "All"] = all(
            out[metric + "Better_" + name] for name in ARCHITECTURES
        )
    for name in ARCHITECTURES:
        out["commonAfterBetter_" + name] = (
            own["after"] > summary["commonArms"][name]["after"]
        )
        utility = arms[name]["utility64"]["requests"]
        out["probeUtilityBetterPre_" + name] = utility["after"] > utility["pre"]
        out["probeUtilityAtLeastPre_" + name] = utility["after"] >= utility["pre"]
    out["commonAfterAll"] = all(
        out["commonAfterBetter_" + name] for name in ARCHITECTURES
    )
    for group in t.GROUPS:
        out["afterNoLoss_" + group] = all(
            cell["net"] >= 0
            for name in ARCHITECTURES
            for cell in vs[name]["after"]["groups"][group].values()
        )
    for kind in ("flip", "hold"):
        cell = own["mode"][kind]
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


def _probe_flags(out, arms):
    own = arms["internal"]
    cost = own["cost"]["requests"]
    for key in t.CONTROLS:
        change = own["probeChange"][key]
        out["probeBetter_" + key] = change["net"] > 0
        out["probeAtLeast_" + key] = change["net"] >= 0
        out["probeFixed_" + key] = change["fixed"] > 0
        out["probeLost_" + key] = change["lost"] > 0
        out["l0ProbeBetter_" + key] = arms["l0"]["probeChange"][key]["net"] > 0
    for key in ("first", "always"):
        out["fewerCalls_" + key] = cost["after"] < cost[key]
        out["noMoreCalls_" + key] = cost["after"] <= cost[key]
        out[key + "Better_pre"] = own[key] > own["pre"]
        out[key + "AtLeast_pre"] = own[key] >= own["pre"]
    out["askAny"] = cost["asks"] > 0
    out["secondAny"] = cost["rechecks"] > 0
    for name in POLICIES:
        other = arms[name]
        out["policyAfterBetter_" + name] = own["after"] > other["after"]
        out["policyPairsBetter_" + name] = own["pairs"] > other["pairs"]
        out["policyFewerCalls_" + name] = (
            cost["after"] < other["cost"]["requests"]["after"]
        )
        out["policySharedFewerCalls_" + name] = (
            own["cost"]["shared"]["after"] < other["cost"]["shared"]["after"]
        )

    for unit, tag in (("requests", ""), ("shared", "Shared"), ("pairs", "Pair")):
        utility = own["utility64"][unit]
        prefix = "policy" + tag + "Utility"
        for name in POLICIES:
            out[prefix + "Better_" + name] = (
                utility["after"] > arms[name]["utility64"][unit]["after"]
            )
        out[prefix + "All"] = all(out[prefix + "Better_" + name] for name in POLICIES)
        for stage in t.CONTROLS:
            out["probe" + tag + "UtilityBetter_" + stage] = (
                utility["after"] > utility[stage]
            )
        for stage in ("first", "always", "after"):
            label = ("probe" if stage == "after" else stage) + tag + "Utility"
            out[label + "AtLeast_pre"] = utility[stage] >= utility["pre"]
            if stage != "after":
                out[label + "Better_pre"] = utility[stage] > utility["pre"]


def flags(summary):
    """Return only preregistered aggregate Boolean comparisons."""
    out = {}
    _architecture_flags(out, summary)
    _probe_flags(out, summary["arms"])
    out["mainPass"] = (
        all(out[m + "All"] for m in GATES) and out["probeUtilityAtLeast_pre"]
    )
    if len(out) != FLAG_COUNT or any(type(v) is not bool for v in out.values()):
        raise ArithmeticError("Invalid Boolean hypothesis schema")
    return out
