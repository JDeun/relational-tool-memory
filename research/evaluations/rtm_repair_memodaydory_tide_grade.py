"""Public replay of TIDE choices and decisions, with bounds on private scores."""

from decimal import Decimal
from itertools import product
from math import isfinite

SEEDS = ("992101", "992102")
CHOICE_ARMS = ("internal", "folded", "direct", "fixed", "zero", "mixture", "flat")
ARMS = CHOICE_ARMS + (
    "before",
    "reverse",
    "edited",
    "withdrawn",
    "restored",
    "oracleAtInternal",
)
_MODES = ("keep", "invert", "fresh", "swap")
_TOOLS = ("6", "7", "8", "9")
_WIDTHS = ("5", "7")
_LANGUAGES = ("en", "ko")
_WORLDS = 576
_ROWS = 2 * _WORLDS


def _keys(value, keys):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f"Expected keys {keys}")


def _stream(value, alphabet):
    if type(value) is not str or len(value) != _ROWS or not set(value) <= set(alphabet):
        raise ValueError(f"Expected {_ROWS} characters from {alphabet}")


def _validate(choices, predictions, stats):
    _keys(choices, CHOICE_ARMS)
    for name, actions in choices.items():
        _stream(actions, {"fixed": "1", "zero": "0"}.get(name, "012"))
    _keys(predictions, ARMS)
    for record in predictions.values():
        _keys(record, ("bits", "defer"))
        _stream(record["bits"], "01")
        _stream(record["defer"], "01")
    if type(stats) is not dict or any(
        type(stats.get(key)) is not bool for key in ("restored", "withdrawn")
    ):
        raise ValueError("Expected private restoration and withdrawal flags")
    _keys(stats.get("brier"), ARMS)
    for value in stats["brier"].values():
        if type(value) is not float or not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Expected finite Brier scores within [0,1]")


def _groups():
    groups = {
        "byMode": {k: [] for k in _MODES},
        "byTool": {k: [] for k in _TOOLS},
        "byN": {k: [] for k in _WIDTHS},
        "byLanguage": {k: [] for k in _LANGUAGES},
        "leaveOneToolOut": {k: [] for k in _TOOLS},
    }
    rows = product(_TOOLS, _WIDTHS, range(6), range(12), _LANGUAGES)
    for i, (t, n, _, e, lang) in enumerate(rows):
        groups["byMode"][_MODES[e % 4]].append(i)
        groups["byTool"][t].append(i)
        groups["byN"][n].append(i)
        groups["byLanguage"][lang].append(i)
        for omitted in _TOOLS:
            if t != omitted:
                groups["leaveOneToolOut"][omitted].append(i)
    return groups


def _counts(indices, hits, deferred, reference):
    correct = sum(hits[i] for i in indices)
    held = sum(deferred[i] for i in indices)
    errors = sum(not hits[i] and not deferred[i] for i in indices)
    fixed = sum(reference[i] and not hits[i] for i in indices)
    answered = len(indices) - held
    return {
        "total": len(indices),
        "correct": correct,
        "deferred": held,
        "nondeferred": answered,
        "nondeferredErrors": errors,
        "nondeferredErrorRate": errors / answered if answered else None,
        "fixedByInternal": fixed,
        "lostByInternal": fixed + correct - sum(reference[i] for i in indices),
    }


def _bounds(counts):
    # Extremal squared errors in sixteenths. Use the closure of each
    # probability interval and allow for floating point aggregation below.
    wrong = counts["nondeferredErrors"]
    right = counts["nondeferred"] - wrong
    held_right = counts["correct"] - right
    held_wrong = counts["deferred"] - held_right
    lo = 9 * wrong + held_right + 4 * held_wrong
    hi = right + 16 * wrong + 4 * held_right + 9 * held_wrong
    return [lo / (16 * counts["total"]), hi / (16 * counts["total"])]


def _diff(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def _score(record, internal, labels, groups, brier):
    bits = record["bits"]
    hits = [v == y for v, y in zip(bits, labels, strict=True)]
    reference = [v == y for v, y in zip(internal["bits"], labels, strict=True)]
    deferred = [v == "1" for v in record["defer"]]
    result = _counts(range(_ROWS), hits, deferred, reference)
    lo, hi = _bounds(result)
    if not lo - 1e-12 <= brier <= hi + 1e-12:
        raise ValueError("Private Brier score incompatible with published predictions")
    result.update(
        {
            "brier": brier,
            "brierRange": [lo, hi],
            "pairedCorrect": sum(
                a and b for a, b in zip(hits[::2], hits[1::2], strict=True)
            ),
            "languageDisagreements": _diff(bits[::2], bits[1::2]),
            "bitDisagreementsInternal": _diff(bits, internal["bits"]),
            "deferDisagreementsInternal": _diff(record["defer"], internal["defer"]),
        }
    )
    for field, parts in groups.items():
        result[field] = {
            name: _counts(indices, hits, deferred, reference)
            for name, indices in parts.items()
        }
    return result


def _seed(labels, choices, predictions, stats, groups):
    _validate(choices, predictions, stats)
    brier = stats["brier"]
    scores = {
        arm: _score(
            predictions[arm], predictions["internal"], labels, groups, brier[arm]
        )
        for arm in ARMS
    }
    actions = {
        arm: {
            "counts": [v.count(a) for a in "012"],
            "disagreeInternal": _diff(v, choices["internal"]),
            "languageDisagreements": _diff(v[::2], v[1::2]),
        }
        for arm, v in choices.items()
    }
    checks = {}
    for arm in ("before", "fixed"):
        # Compare the published decimal values without a binary rounding
        # penalty at the preregistered inclusive 0.005 boundary.
        gap = Decimal(str(brier[arm])) - Decimal(str(brier["internal"]))
        checks[arm + "Brier"] = gap >= Decimal("0.005")
        checks[arm + "Accuracy"] = (
            scores["internal"]["correct"] >= scores[arm]["correct"]
        )
    for arm, reference in (("restored", "internal"), ("withdrawn", "before")):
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
        "selectionBrierGap": brier["oracleAtInternal"] - brier["mixture"],
        "readoutBrierGap": brier["internal"] - brier["oracleAtInternal"],
    }


def grade(targets, choices, predictions, stats):
    """Score 576 worlds with two independent language decisions per world.

    A fix means internal was right where the comparator was wrong. A loss is
    the reverse. The active-improvement criterion is distinct from adoption.
    """
    if (
        type(targets) is not list
        or len(targets) != _WORLDS
        or any(type(y) is not int or y not in (0, 1) for y in targets)
    ):
        raise ValueError("Expected 576 binary integer targets")
    for payload in (choices, predictions, stats):
        _keys(payload, SEEDS)
    labels = "".join(str(y) * 2 for y in targets)
    groups = _groups()
    seeds = {
        seed: _seed(labels, choices[seed], predictions[seed], stats[seed], groups)
        for seed in SEEDS
    }
    return {
        "activeImprovement": all(row["activeImprovement"] for row in seeds.values()),
        "seeds": seeds,
    }
