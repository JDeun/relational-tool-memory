"""Public SCOPE decisions, matched lane contrasts and private-score bounds.

Each world has two target labels. Wording and language variants are repeated
measurements of those labels, not additional independent worlds.
"""

from decimal import Decimal
from itertools import product
from math import isfinite

if __package__:
    from . import rtm_repair_memodaydory_tide_grade as tide
else:
    import rtm_repair_memodaydory_tide_grade as tide

SEEDS = ("992301", "992302")
CHOICE_ARMS = (
    "internal",
    "folded",
    "direct",
    "linear",
    "zero",
    "reverse",
    "noKey",
    "noValue",
    "neutralHistory",
    "swap",
    "uniform",
    "fixed",
    "upper",
)
ARMS = CHOICE_ARMS + ("before", "edited", "withdrawn", "restored", "upperAtInternal")
_TOOLS = tuple(str(t) for t in range(8, 16))
_NOTES = tuple((i, j) for i, j in product(range(6), repeat=2) if (i + j) % 2 == 1)
_VARIANTS = ("plain", "paraphrase", "distractor")
_LANES = ("local", "remote")
_LANGUAGES = ("en", "ko")


def _groups():
    groups = {
        "byTool": {t: [] for t in _TOOLS},
        "leaveOneToolOut": {t: [] for t in _TOOLS},
        "byVariant": {v: [] for v in _VARIANTS},
        "byLane": {lane: [] for lane in _LANES},
        "byLanguage": {lang: [] for lang in _LANGUAGES},
    }
    rows = product(_TOOLS, _NOTES, _VARIANTS, _LANES, _LANGUAGES)
    for k, (t, _, v, lane, lang) in enumerate(rows):
        groups["byTool"][t].append(k)
        groups["byVariant"][v].append(k)
        groups["byLane"][lane].append(k)
        groups["byLanguage"][lang].append(k)
        for omitted in _TOOLS:
            if t != omitted:
                groups["leaveOneToolOut"][omitted].append(k)
    return groups


def _stream(bits, n):
    if type(bits) is not str or len(bits) != n or set(bits) - {"0", "1"}:
        raise ValueError("Expected a complete binary decision stream")


def _validate(choices, predictions, stats, lanes):
    n = len(lanes)
    tide._keys(choices, CHOICE_ARMS)
    for actions in choices.values():
        _stream(actions, n)
    if choices["fixed"] != "0" * n or choices["upper"] != lanes:
        raise ValueError("Invalid fixed or upper actions")
    tide._keys(predictions, ARMS)
    for record in predictions.values():
        tide._keys(record, ("bits", "defer"))
        _stream(record["bits"], n)
        _stream(record["defer"], n)
    if type(stats) is not dict or any(
        type(stats.get(k)) is not bool
        for k in ("restored", "withdrawn", "generalIdentity")
    ):
        raise ValueError(
            "Expected private restoration, withdrawal and general identity flags"
        )
    tide._keys(stats.get("brier"), ARMS)
    for brier in stats["brier"].values():
        if type(brier) is not float or not isfinite(brier) or not 0 <= brier <= 1:
            raise ValueError("Expected finite Brier scores in [0,1]")


def _variants(bits):
    # Compare the same world, lane and language against its plain wording.
    return {
        name: sum(
            bits[i + k] != bits[i + 4 * v + k]
            for i in range(0, len(bits), 12)
            for k in range(4)
        )
        for v, name in enumerate(_VARIANTS)
        if v
    }


def _lane_pairs(bits, labels, hits):
    # Local and remote predictions for one wording/language are two rows apart.
    by_variant = {}
    for v, name in enumerate(_VARIANTS):
        by_variant[name] = {}
        for lang_id, lang in enumerate(_LANGUAGES):
            offsets = range(4 * v + lang_id, len(bits), 12)
            opposite = [k for k in offsets if labels[k] != labels[k + 2]]
            same = [k for k in offsets if labels[k] == labels[k + 2]]
            by_variant[name][lang] = {
                "opposite": len(opposite),
                "oppositeFlips": sum(bits[k] != bits[k + 2] for k in opposite),
                "oppositeBothCorrect": sum(hits[k] and hits[k + 2] for k in opposite),
                "same": len(same),
                "sameFlips": sum(bits[k] != bits[k + 2] for k in same),
                "sameBothCorrect": sum(hits[k] and hits[k + 2] for k in same),
            }
    cells = [cell for langs in by_variant.values() for cell in langs.values()]
    return {
        **{key: sum(cell[key] for cell in cells) for key in cells[0]},
        "byVariantLanguage": by_variant,
    }


def _score(record, internal, labels, groups, brier):
    bits = record["bits"]
    hits = [v == y for v, y in zip(bits, labels, strict=True)]
    reference = [v == y for v, y in zip(internal["bits"], labels, strict=True)]
    deferred = [v == "1" for v in record["defer"]]
    counts = tide._counts(range(len(labels)), hits, deferred, reference)
    lo, hi = tide._bounds(counts)
    if not lo - 1e-12 <= brier <= hi + 1e-12:
        raise ValueError("Private Brier score incompatible with public decisions")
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
        "variantDisagreements": _variants(bits),
        "lanePairs": _lane_pairs(bits, labels, hits),
        **{
            field: {
                name: tide._counts(indices, hits, deferred, reference)
                for name, indices in parts.items()
            }
            for field, parts in groups.items()
        },
    }


def _actions(bits, internal, lanes):
    n = len(lanes)
    disagree = tide._diff(bits, internal)
    matches = n - tide._diff(bits, lanes)
    return {
        "counts": [bits.count(v) for v in "01"],
        "agreeInternal": n - disagree,
        "disagreeInternal": disagree,
        "languageDisagreements": tide._diff(bits[::2], bits[1::2]),
        "laneMatches": matches,
        "laneMatchRate": matches / n,
        "variantDisagreements": _variants(bits),
    }


def _seed(labels, lanes, choices, predictions, stats, groups):
    _validate(choices, predictions, stats, lanes)
    brier = stats["brier"]
    scores = {
        arm: _score(
            predictions[arm], predictions["internal"], labels, groups, brier[arm]
        )
        for arm in ARMS
    }
    actions = {
        arm: _actions(bits, choices["internal"], lanes) for arm, bits in choices.items()
    }
    checks = {}
    for arm in ("uniform", "fixed"):
        gap = Decimal(str(brier[arm])) - Decimal(str(brier["internal"]))
        checks[arm + "Brier"] = gap >= Decimal("0.005")
        checks[arm + "Accuracy"] = (
            scores["internal"]["correct"] >= scores[arm]["correct"]
        )
    checks["laneMatches"] = 20 * actions["internal"]["laneMatches"] >= 13 * len(lanes)
    for arm, reference in (("restored", "internal"), ("withdrawn", "before")):
        checks[arm] = (
            stats[arm]
            and predictions[arm] == predictions[reference]
            and brier[arm] == brier[reference]
        )
    checks["generalIdentity"] = stats["generalIdentity"]
    return {
        "mechanism": all(checks.values()),
        "criteria": checks,
        "restored": checks["restored"],
        "withdrawn": checks["withdrawn"],
        "generalIdentity": checks["generalIdentity"],
        "stats": stats,
        "scores": scores,
        "choices": actions,
        "vsDirect": {
            "brierGain": brier["direct"] - brier["internal"],
            "correctGain": scores["internal"]["correct"] - scores["direct"]["correct"],
            "laneMatchGain": actions["internal"]["laneMatches"]
            - actions["direct"]["laneMatches"],
        },
    }


def grade(targets, choices, predictions, stats):
    """Evaluate the two-seed mechanism independently of learned direct gains."""
    if (
        type(targets) is not list
        or len(targets) != len(_TOOLS) * len(_NOTES)
        or any(
            type(pair) is not list
            or len(pair) != 2
            or any(type(y) is not int or y not in (0, 1) for y in pair)
            for pair in targets
        )
    ):
        raise ValueError("Expected two binary targets per world")
    for payload in (choices, predictions, stats):
        tide._keys(payload, SEEDS)
    labels = "".join((str(a) * 2 + str(b) * 2) * 3 for a, b in targets)
    lanes = "0011" * 3 * len(targets)
    groups = _groups()
    seeds = {
        s: _seed(labels, lanes, choices[s], predictions[s], stats[s], groups)
        for s in SEEDS
    }
    return {
        "worlds": len(targets),
        "rows": len(labels),
        "mechanism": all(row["mechanism"] for row in seeds.values()),
        "seeds": seeds,
    }
