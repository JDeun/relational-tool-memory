"""BASIN public decisions and feasibility bounds for private Brier scores.

The Tide schedule is shared. Here the four byMode groups identify the
dominant law for each episode, never its sampled hidden regime.
"""

from decimal import Decimal
from math import isfinite

if __package__:
    from . import rtm_repair_memodaydory_tide_grade as tide
else:
    import rtm_repair_memodaydory_tide_grade as tide

SEEDS = ("992201", "992202")
CHOICE_ARMS = (
    "internal",
    "folded",
    "direct",
    "uniform",
    "counts",
    "hierarchy",
    "fixed",
    "reverse",
    "zero",
)
ARMS = CHOICE_ARMS + (
    "edited",
    "withdrawn",
    "restored",
    "before",
    "hierarchyAtInternal",
)


def _validate(choices, predictions, stats):
    tide._keys(choices, CHOICE_ARMS)
    for arm, actions in choices.items():
        tide._stream(actions, "1" if arm == "fixed" else "012")
    tide._keys(predictions, ARMS)
    for record in predictions.values():
        tide._keys(record, ("bits", "defer"))
        tide._stream(record["bits"], "01")
        tide._stream(record["defer"], "01")
    if type(stats) is not dict or any(
        type(stats.get(key)) is not bool for key in ("restored", "withdrawn")
    ):
        raise ValueError("Expected private restoration and withdrawal flags")
    tide._keys(stats.get("brier"), ARMS)
    for brier in stats["brier"].values():
        if type(brier) is not float or not isfinite(brier) or not 0 <= brier <= 1:
            raise ValueError("Expected a finite Brier score within [0,1]")


def _seed(labels, choices, predictions, stats, groups):
    _validate(choices, predictions, stats)
    brier = stats["brier"]
    scores = {
        arm: tide._score(
            predictions[arm], predictions["internal"], labels, groups, brier[arm]
        )
        for arm in ARMS
    }
    actions = {
        arm: {
            "counts": [v.count(a) for a in "012"],
            "disagreeInternal": tide._diff(v, choices["internal"]),
            "languageDisagreements": tide._diff(v[::2], v[1::2]),
        }
        for arm, v in choices.items()
    }
    checks = {}
    for arm in ("uniform", "fixed"):
        # The inclusive threshold applies to the published decimal scores.
        gap = Decimal(str(brier[arm])) - Decimal(str(brier["internal"]))
        checks[arm + "Brier"] = gap >= Decimal("0.005")
        checks[arm + "Accuracy"] = (
            scores["internal"]["correct"] >= scores[arm]["correct"]
        )
    for arm, reference in (("withdrawn", "before"), ("restored", "internal")):
        checks[arm] = (
            stats[arm]
            and predictions[arm] == predictions[reference]
            and brier[arm] == brier[reference]
        )
    return {
        "activeImprovement": all(checks.values()),
        "criteria": checks,
        "restored": checks["restored"],
        "withdrawn": checks["withdrawn"],
        "stats": stats,
        "scores": scores,
        "choices": actions,
        "selectionBrierGap": brier["hierarchyAtInternal"] - brier["hierarchy"],
        "readoutBrierGap": brier["internal"] - brier["hierarchyAtInternal"],
    }


def grade(targets, choices, predictions, stats):
    """Check active improvement over uniform and fixed for both seeds.

    Counts cover decisions in two languages per episode. The paired counts
    cover episodes. Passing this check does not establish adoption.
    """
    if (
        type(targets) is not list
        or len(targets) != tide._WORLDS
        or any(type(y) is not int or y not in (0, 1) for y in targets)
    ):
        raise ValueError("Expected 576 binary integer targets")
    for payload in (choices, predictions, stats):
        tide._keys(payload, SEEDS)
    labels = "".join(str(y) * 2 for y in targets)
    groups = tide._groups()
    seeds = {
        seed: _seed(labels, choices[seed], predictions[seed], stats[seed], groups)
        for seed in SEEDS
    }
    return {
        "activeImprovement": all(row["activeImprovement"] for row in seeds.values()),
        "seeds": seeds,
    }
