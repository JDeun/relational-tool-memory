"""Public Duet validation grading. No model, activation files or tensor runtime.

Each episode contributes English then Korean. A paired decision compares two
different worlds in one language. Translations never increase the number of
independent worlds. Continuous errors and bitwise restoration require the
private replay and are labelled separately from counts rebuilt here.
"""

from collections import defaultdict
from math import isfinite

if __package__:
    from .rtm_repair_memodaydory_duet_audit import audit
else:
    from rtm_repair_memodaydory_duet_audit import audit

SEEDS = ("991001", "991002")
ARMS = (
    "chosen",
    "folded",
    "tangent",
    "plain",
    "zero",
    "reverse",
    "edited",
    "withdrawn",
    "restored",
    "orthogonal",
    "irrelevant",
    "single",
    "memory",
    "posterior",
)


def _keys(obj, keys, name):
    if type(obj) is not dict or obj.keys() != set(keys):
        raise ValueError(f"Unexpected keys in {name}")


def _number(value, name):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"Invalid nonnegative number for {name}")


def _pairs(episodes, targets, tools):
    """Match on the same orthogonal pair, keeping it out of chosen evidence."""
    groups = defaultdict(list)
    for i, (tool, row) in enumerate(zip(tools, episodes, strict=True)):
        past = tuple(map(tuple, row["past"]))
        other = tuple(map(tuple, row["probes"][1]))
        groups[tool, row["x"], past, other].append(i)
    pairs = []
    for indices in groups.values():
        if len(indices) != 2:
            raise ValueError("Expected exactly two worlds per matched history")
        i, j = indices
        a, b = (episodes[k]["probes"][0] for k in (i, j))
        if (
            targets[i] == targets[j]
            or a[0] != b[0]
            or a[1][:2] != b[1][:2]
            or a[1][2] == b[1][2]
        ):
            raise ValueError("Matched worlds must differ in setting 1 and target")
        pairs.append((i, j))
    return pairs


def _check_views(episodes, tools, predictions):
    # Equal legal histories in one language must not yield selector-dependent
    # decisions. Edited histories are checked against their real twins below.
    for arm in ARMS:
        seen = {}
        for i, (tool, row) in enumerate(zip(tools, episodes, strict=True)):
            chosen, orthogonal, irrelevant = row["probes"]
            probe = {
                "orthogonal": orthogonal,
                "irrelevant": irrelevant,
                "plain": [],
                "zero": [],
                "withdrawn": chosen[:1],
            }.get(arm, chosen)
            key = tool, row["x"], tuple(map(tuple, row["past"] + probe))
            decisions = tuple(
                predictions[arm][k][2 * i : 2 * i + 2] for k in ("bits", "defer")
            )
            if seen.setdefault(key, decisions) != decisions:
                raise ValueError(
                    f"Inconsistent decisions for identical evidence in {arm}"
                )


def _check_brier(score, hits, deferred):
    """Bound the squared error from the two published threshold indicators."""
    _number(score, "brier")
    # Squared distances to the target, multiplied by 16. A correct deferred
    # decision has distance between 1/4 and 1/2, an incorrect one 1/2 to 3/4.
    bounds = {
        (True, False): (0, 1),
        (True, True): (1, 4),
        (False, True): (4, 9),
        (False, False): (9, 16),
    }
    low = high = 0
    for key in zip(hits, deferred, strict=True):
        a, b = bounds[key]
        low += a
        high += b
    if not low / (16 * len(hits)) - 1e-12 <= score <= high / (16 * len(hits)) + 1e-12:
        raise ValueError("Brier score incompatible with decisions and deferrals")


def _arm(record, chosen, targets, pairs, tools, brier):
    bits, defer = record["bits"], record["defer"]
    hits = [int(b) == targets[i // 2] for i, b in enumerate(bits)]
    deferred = [d == "1" for d in defer]
    _check_brier(brier, hits, deferred)
    n = len(hits)
    flips = sum(a != b for a, b in zip(chosen["bits"], bits, strict=True))
    fixed = sum(hit and bits[i] != chosen["bits"][i] for i, hit in enumerate(hits))
    both = [hits[2 * i + k] and hits[2 * j + k] for i, j in pairs for k in (0, 1)]
    opposite = sum(bits[2 * i + k] != bits[2 * j + k] for i, j in pairs for k in (0, 1))
    correct = sum(hits)
    by_tool = {
        str(t): sum(
            hits[2 * i] + hits[2 * i + 1] for i, tool in enumerate(tools) if tool == t
        )
        for t in sorted(set(tools))
    }
    return {
        "correct": correct,
        "bothLanguagesCorrect": sum(hits[i] and hits[i + 1] for i in range(0, n, 2)),
        "deferred": sum(deferred),
        "answered": n - sum(deferred),
        "answeredCorrect": sum(
            hit and not d for hit, d in zip(hits, deferred, strict=True)
        ),
        "agreeChosen": n - flips,
        "flips": flips,
        "fixedVsChosen": fixed,
        "lostVsChosen": flips - fixed,
        "deferChanges": sum(
            a != b for a, b in zip(chosen["defer"], defer, strict=True)
        ),
        "oppositeDecisions": opposite,
        "pairsBothCorrect": sum(both),
        "pairsBothLanguagesCorrect": sum(
            both[i] and both[i + 1] for i in range(0, len(both), 2)
        ),
        "language": {
            lang: {
                "correct": sum(hits[k::2]),
                "pairsBothCorrect": sum(both[k::2]),
                "deferred": sum(deferred[k::2]),
            }
            for k, lang in enumerate(("en", "ko"))
        },
        "byTool": by_tool,
        "leaveOneToolOut": {t: correct - h for t, h in by_tool.items()},
    }


def _validate(pred, stats, n):
    _keys(pred, ARMS, "predictions")
    for arm, record in pred.items():
        _keys(record, ("bits", "defer"), arm)
        for field, column in record.items():
            if type(column) is not str or len(column) != n or set(column) - {"0", "1"}:
                raise ValueError(f"Invalid {arm}.{field} bitstring")
    flags = (
        "restored",
        "stateRestored",
        "scoreRestored",
        "stateChanged",
        "shiftRestored",
    )
    _keys(
        stats,
        (
            *flags,
            "foldError",
            "tangentError",
            "foldBitChanges",
            "tangentBitChanges",
            "brier",
        ),
        "private replay",
    )
    _keys(stats["brier"], ARMS, "brier")
    for k in flags:
        if type(stats[k]) is not bool:
            raise ValueError(f"Expected boolean {k}")
    if stats["restored"] != (stats["stateRestored"] and stats["scoreRestored"]):
        raise ValueError("Inconsistent private restoration flags")
    if stats["scoreRestored"] and (
        pred["restored"] != pred["chosen"]
        or stats["brier"]["restored"] != stats["brier"]["chosen"]
    ):
        raise ValueError("Published restoration contradicts replay")
    for arm in ("zero", "withdrawn"):
        if (
            pred[arm] != {"bits": "0" * n, "defer": "1" * n}
            or stats["brier"][arm] != 0.25
        ):
            raise ValueError(f"{arm} must have zero logit")
    for name in ("fold", "tangent"):
        _number(stats[name + "Error"], name + "Error")
        if type(stats[name + "BitChanges"]) is not int:
            raise ValueError(f"Expected integer {name}BitChanges")


def _seed(episodes, targets, tools, pairs, pred, stats):
    n = 2 * len(episodes)
    _validate(pred, stats, n)
    _check_views(episodes, tools, pred)
    for i, j in pairs:
        for field in ("bits", "defer"):
            chosen, edited = pred["chosen"][field], pred["edited"][field]
            if (
                edited[2 * i : 2 * i + 2] != chosen[2 * j : 2 * j + 2]
                or edited[2 * j : 2 * j + 2] != chosen[2 * i : 2 * i + 2]
            ):
                raise ValueError("Edited decision differs from actual opposite history")

    brier = stats["brier"]
    arms = {
        arm: _arm(pred[arm], pred["chosen"], targets, pairs, tools, brier[arm])
        for arm in ARMS
    }
    candidate = arms["chosen"]
    if (
        arms["posterior"]["correct"] != n
        or arms["posterior"]["deferred"]
        or brier["posterior"] != 0
    ):
        raise ValueError("Exact posterior disagrees with the scalar audit")
    for arm, name in (("folded", "fold"), ("tangent", "tangent")):
        if stats[name + "BitChanges"] != arms[arm]["flips"]:
            raise ValueError(f"Wrong number of {name} sign changes")
        if stats[name + "Error"] == 0 and (
            pred[arm] != pred["chosen"] or brier[arm] != brier["chosen"]
        ):
            raise ValueError(
                f"Identical {name} logits reported with different decisions or scores"
            )

    restored = pred["restored"] == pred["chosen"]
    checks = {
        "chosen": 10 * candidate["correct"] >= 9 * n,
        "pairs": 20 * candidate["pairsBothCorrect"] >= 17 * 2 * len(pairs),
        "orthogonal": 10 * arms["orthogonal"]["deferred"] >= 9 * n,
        "irrelevant": 10 * arms["irrelevant"]["deferred"] >= 9 * n,
        "edited": 10 * arms["edited"]["flips"] >= 9 * n,
        "withdrawn": arms["withdrawn"]["deferred"] == n,
        "publicRestored": restored,
        "privateRestored": stats["restored"],
    }
    gap = candidate["correct"] - arms["single"]["correct"]
    return {
        "arms": arms,
        "checks": checks,
        "mechanism": all(checks.values()),
        "pairLoss": gap > 0 or (gap == 0 and brier["chosen"] < brier["single"]),
        "editedOppositeCorrect": n - arms["edited"]["correct"],
        "editedFlipsToOppositeTruth": arms["edited"]["lostVsChosen"],
        "privateReplay": stats,
    }


def grade(episodes, targets, predictions, stats):
    """Grade the frozen validation split only. All public metrics are counts."""
    evidence = audit(episodes, targets)
    _keys(predictions, SEEDS, "prediction seeds")
    _keys(stats, SEEDS, "replay seeds")
    tools = [8 + i // 96 for i in range(len(episodes))]
    pairs = _pairs(episodes, targets, tools)
    if len(pairs) != evidence["matchedPairs"]:
        raise ValueError("Pair count disagrees with independent replay")
    results = {
        seed: _seed(episodes, targets, tools, pairs, predictions[seed], stats[seed])
        for seed in SEEDS
    }
    return {
        "audit": evidence,
        "rows": 2 * len(episodes),
        "pairedRows": 2 * len(pairs),
        "tools": len(set(tools)),
        "rowsPerTool": 2 * tools.count(tools[0]),
        "seeds": results,
        "mechanism": all(s["mechanism"] for s in results.values()),
        "pairLoss": all(s["pairLoss"] for s in results.values()),
        # The exact direct arm saturates the accuracy ceiling on this panel.
        "adopted": False,
    }
