"""Public QUAY grading. The 56 presentations of one world are not independent.

Only the scorer sees the true link orientation and an ambiguous request's
actual role. Reversing every observed link also reverses the true orientation,
leaving the link majority's reliability unchanged. A nuisance reversal only
complements the old outputs, preserving their paired effects.
"""

from decimal import Decimal
from itertools import product
from math import isfinite

if __package__:
    from . import rtm_repair_memodaydory_tide_grade as tide
else:
    import rtm_repair_memodaydory_tide_grade as tide

SEEDS = ("992501", "992502")
CHOICE_ARMS = (
    "internal",
    "folded",
    "late",
    "erased",
    "reverse",
    "direct",
    "linear",
    "joint",
    "uniform",
    "fixed",
    "upper",
    "noPrior",
    "certain",
    "edited",
    "withdrawn",
    "restored",
)
ARMS = CHOICE_ARMS + ("before", "upperAtInternal")
_TOOLS = tuple(str(t) for t in range(8, 16))
_WORLDS_PER_TOOL = 16
_ROLES = ("add", "remove", "ambiguous")
_FORMS = ("plain", "correction", "negation", "ambiguous")
_TYPES = (
    "plainAdd",
    "plainRemove",
    "correctionAdd",
    "correctionRemove",
    "negationAdd",
    "negationRemove",
    "ambiguous",
)
_CONTROLS = ("folded", "late", "direct", "linear", "joint")
_LANGUAGES = ("en", "ko")
_NUISANCE_OFFSET = len(_TYPES) * len(_LANGUAGES)
_FLIP_OFFSET = 2 * _NUISANCE_OFFSET


def _bit(value):
    return type(value) is int and value in (0, 1)


def _pair(values):
    return type(values) is list and len(values) == 2 and all(map(_bit, values))


def _panel(history, targets):
    n = len(_TOOLS) * _WORLDS_PER_TOOL
    if any(type(rows) is not list or len(rows) != n for rows in (history, targets)):
        raise ValueError("Expected the complete QUAY validation split")
    groups = {
        "byTool": {t: [] for t in _TOOLS},
        "leaveOneToolOut": {t: [] for t in _TOOLS},
        "byRole": {role: [] for role in _ROLES},
        "byLanguage": {lang: [] for lang in _LANGUAGES},
        "byRequest": {"explicit": [], "ambiguous": []},
        "byForm": {form: [] for form in _FORMS},
        "byType": {kind: [] for kind in _TYPES},
        "bySignal": {"unanimous": [], "split": []},
        "byLinkMajority": {"right": [], "wrong": []},
        "byRequestMajority": {"match": [], "tie": [], "oppose": []},
    }
    lanes, labels = [], []
    pairs = {"opposite": [], "same": []}
    for w, (row, target) in enumerate(zip(history, targets, strict=True)):
        tide._keys(row, ("links", "old", "requests", "anchor"))
        tide._keys(target, ("outcomes", "ambiguous", "orientation"))
        links, requests = row["links"], row["requests"]
        if (
            type(links) is not list
            or len(links) != 3
            or not all(map(_pair, links))
            or type(requests) is not list
            or len(requests) != 6
            or not all(map(_bit, requests))
            or not _pair(target["outcomes"])
            or not _bit(target["ambiguous"])
            or not _bit(target["orientation"])
        ):
            raise ValueError("Malformed links, request history or target")
        votes = sum(role ^ location for role, location in links)
        signal = "unanimous" if votes in (0, 3) else "split"
        orientation = target["orientation"]
        quality = "right" if (votes >= 2) == orientation else "wrong"
        past = sum(requests)
        answers = target["outcomes"]
        t = _TOOLS[w // _WORLDS_PER_TOOL]
        kind = "opposite" if answers[0] != answers[1] else "same"
        for f, _, p, lang in product(
            range(2), range(2), range(len(_TYPES)), _LANGUAGES
        ):
            i = len(labels)
            ambiguous = p == 6
            role = target["ambiguous"] if ambiguous else p % 2
            lane = role ^ orientation ^ f
            labels.append(str(answers[lane]))
            lanes.append(str(lane))
            if not f:
                pairs[kind].append(i)
            relation = (
                "tie" if past == 3 else ("match" if (past > 3) == role else "oppose")
            )
            groups["byTool"][t].append(i)
            groups["byRole"][_ROLES[2 if ambiguous else role]].append(i)
            groups["byLanguage"][lang].append(i)
            groups["byRequest"]["ambiguous" if ambiguous else "explicit"].append(i)
            groups["byForm"][_FORMS[p // 2]].append(i)
            groups["byType"][_TYPES[p]].append(i)
            groups["bySignal"][signal].append(i)
            groups["byLinkMajority"][quality].append(i)
            groups["byRequestMajority"][relation].append(i)
            for other in _TOOLS:
                if other != t:
                    groups["leaveOneToolOut"][other].append(i)
    return "".join(labels), "".join(lanes), groups, pairs


def _validate(choices, predictions, stats, lanes):
    def stream(value):
        if (
            type(value) is not str
            or len(value) != len(lanes)
            or set(value) - {"0", "1"}
        ):
            raise ValueError("Expected complete binary decision streams")

    tide._keys(choices, CHOICE_ARMS)
    for value in choices.values():
        stream(value)
    # The role-informed comparison still sees noisy links.
    if "1" in choices["fixed"]:
        raise ValueError("Fixed policy must check location zero")
    tide._keys(predictions, ARMS)
    for record in predictions.values():
        tide._keys(record, ("bits", "defer"))
        stream(record["bits"])
        stream(record["defer"])
    if type(stats) is not dict or any(
        type(stats.get(k)) is not bool
        for k in ("restored", "withdrawn", "generalIdentity", "foldExact")
    ):
        raise ValueError("Missing private verification flags")
    tide._keys(stats.get("brier"), ARMS)
    if any(
        type(v) is not float or not isfinite(v) or not 0 <= v <= 1
        for v in stats["brier"].values()
    ):
        raise ValueError("Expected finite Brier scores in [0,1]")


def _nuisance(bits):
    return sum(
        v != bits[i + _NUISANCE_OFFSET]
        for i, v in enumerate(bits)
        if i % _FLIP_OFFSET < _NUISANCE_OFFSET
    )


def _flips(bits, hits, pairs):
    return {
        name: {
            "pairs": len(indices),
            "flips": sum(bits[i] != bits[i + _FLIP_OFFSET] for i in indices),
            "bothCorrect": sum(hits[i] and hits[i + _FLIP_OFFSET] for i in indices),
        }
        for name, indices in pairs.items()
    }


def _score(record, internal, labels, groups, pairs, brier):
    bits = record["bits"]
    hits = [a == b for a, b in zip(bits, labels, strict=True)]
    reference = [a == b for a, b in zip(internal["bits"], labels, strict=True)]
    deferred = [d == "1" for d in record["defer"]]
    counts = tide._counts(range(len(labels)), hits, deferred, reference)
    lo, hi = tide._bounds(counts)
    if not lo - 1e-12 <= brier <= hi + 1e-12:
        raise ValueError("Private Brier score incompatible with sealed decisions")
    return {
        **counts,
        "brier": brier,
        "brierRange": [lo, hi],
        "pairedCorrect": sum(
            a and b for a, b in zip(hits[::2], hits[1::2], strict=True)
        ),
        "languageDisagreements": tide._diff(bits[::2], bits[1::2]),
        "bitDisagreementsInternal": tide._diff(bits, internal["bits"]),
        "deferDisagreementsInternal": tide._diff(record["defer"], internal["defer"]),
        "bindingPairs": _flips(bits, hits, pairs),
        "nuisanceBitChanges": _nuisance(bits),
        "nuisanceDeferChanges": _nuisance(record["defer"]),
        **{
            field: {
                name: tide._counts(indices, hits, deferred, reference)
                for name, indices in parts.items()
            }
            for field, parts in groups.items()
        },
    }


def _action(bits, internal, lanes, groups, pairs):
    hits = [a == b for a, b in zip(bits, lanes, strict=True)]
    explicit = groups["byRequest"]["explicit"]
    matches = sum(hits[i] for i in explicit)
    return {
        "counts": [bits.count(v) for v in "01"],
        "disagreeInternal": tide._diff(bits, internal),
        "languageDisagreements": tide._diff(bits[::2], bits[1::2]),
        "laneMatches": sum(hits),
        "explicitMatches": matches,
        "explicitTotal": len(explicit),
        "explicitRate": matches / len(explicit),
        "bindingPairs": _flips(bits, hits, pairs),
        "nuisanceChanges": _nuisance(bits),
        **{
            field: {
                name: sum(hits[i] for i in indices) for name, indices in parts.items()
            }
            for field, parts in groups.items()
        },
    }


def _seed(panel, choices, predictions, stats):
    labels, lanes, groups, pairs = panel
    _validate(choices, predictions, stats, lanes)
    brier = stats["brier"]
    scores = {
        arm: _score(
            predictions[arm], predictions["internal"], labels, groups, pairs, brier[arm]
        )
        for arm in ARMS
    }
    actions = {
        arm: _action(value, choices["internal"], lanes, groups, pairs)
        for arm, value in choices.items()
    }
    internal = scores["internal"]
    action = actions["internal"]
    checks = {
        "explicit": 10 * action["explicitMatches"] >= 7 * action["explicitTotal"],
        "nuisanceActions": action["nuisanceChanges"] == 0,
        "nuisanceBits": internal["nuisanceBitChanges"] == 0,
        "nuisanceDefer": internal["nuisanceDeferChanges"] == 0,
        "generalIdentity": stats["generalIdentity"],
        "foldExact": stats["foldExact"]
        and choices["folded"] == choices["internal"]
        and predictions["folded"] == predictions["internal"],
    }
    for arm in ("uniform", "fixed"):
        gap = Decimal(str(brier[arm])) - Decimal(str(brier["internal"]))
        checks[arm + "Brier"] = gap >= Decimal("0.005")
        checks[arm + "Accuracy"] = internal["correct"] >= scores[arm]["correct"]
    for arm, reference in (
        ("restored", "internal"),
        ("withdrawn", "uniform"),
        ("erased", "uniform"),
    ):
        checks[arm] = (
            (arm == "erased" or stats[arm])
            and choices[arm] == choices[reference]
            and predictions[arm] == predictions[reference]
            and brier[arm] == brier[reference]
        )

    def comparison(arm):
        return {
            "brierGain": brier[arm] - brier["internal"],
            "correctGain": internal["correct"] - scores[arm]["correct"],
            "explicitGain": action["explicitMatches"] - actions[arm]["explicitMatches"],
        }

    # Exclusion is performed after prediction. No new fit or shared answers.
    accuracy = {}
    for arm in _CONTROLS:
        gain = internal["correct"] - scores[arm]["correct"]
        leave = {
            t: internal["leaveOneToolOut"][t]["correct"]
            - scores[arm]["leaveOneToolOut"][t]["correct"]
            for t in _TOOLS
        }
        accuracy[arm] = {
            "correctGain": gain,
            "leaveOneToolOut": leave,
            "strict": gain > 0 and min(leave.values()) > 0,
        }

    return {
        "accuracyByControl": accuracy,
        "strictAccuracy": all(v["strict"] for v in accuracy.values()),
        "criteria": checks,
        "mechanism": all(checks.values()),
        "scores": scores,
        "choices": actions,
        "stats": stats,
        "vsDirect": comparison("direct"),
        "vsLate": comparison("late"),
        "vsImmediate": comparison("late"),  # Legacy summary field.
    }


def grade(history, targets, choices, predictions, stats):
    """Audit both seeds without making direct-model superiority a mechanism gate."""
    panel = _panel(history, targets)
    for obj in (choices, predictions, stats):
        tide._keys(obj, SEEDS)
    seeds = {s: _seed(panel, choices[s], predictions[s], stats[s]) for s in SEEDS}
    return {
        "worlds": len(history),
        "rows": len(panel[0]),
        "mechanism": all(seed["mechanism"] for seed in seeds.values()),
        "strictAccuracy": all(seed["strictAccuracy"] for seed in seeds.values()),
        "seeds": seeds,
    }
