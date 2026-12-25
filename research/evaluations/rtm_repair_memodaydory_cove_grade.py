"""COVE aggregate grading inside the sealed worker.

Each world contributes 48 presentations. All pairings and exclusion tests
are retrospective. No per-world or per-prompt decisions or outcomes leave
this scorer. The history majority strata use paired changes, not raw bits.
"""

from itertools import product
from math import isfinite

SEEDS = ("993101", "993102")
ARMS = (
    "internal",
    "constant",
    "direct",
    "linear",
    "joint",
    "folded",
    "erased",
    "reverse",
    "shuffle",
    "majority",
    "oracleNoise",
    "edited",
    "withdrawn",
    "restored",
    "nuisance",
    "skip",
    "effects",
    "plug",
    "plugLinear",
)
CONTROLS = (
    "constant",
    "direct",
    "linear",
    "joint",
    "erased",
    "majority",
    "effects",
    "plug",
    "plugLinear",
    "folded",
)
_TOOLS = tuple(map(str, range(8, 16)))
_WORLDS_PER_TOOL = 16
_ROWS_PER_WORLD = 48
_FIELDS = ("bits", "defer", "prior", "role", "lane")
_ACTIONS = ("effect0", "effect1", "wiring", "convention", "skip")
_FORMS = ("alias", "explicit", "correction")
_LANGS = ("en", "ko")
_SIGNALS = ("0", "1", "2", "3")


def _length(obj, n):
    if type(obj) is not list or len(obj) != n:
        raise ValueError(f"Expected a list of length {n}")


def _keys(obj, names):
    if type(obj) is not dict or set(obj) != set(names):
        raise ValueError("Unexpected record keys")


def _bits(obj, n):
    _length(obj, n)
    if any(type(x) is not int or x not in (0, 1) for x in obj):
        raise ValueError("Expected plain binary observations")


def _majorities(row):
    _length(row, 6)
    if type(row[4]) is not int or row[4] not in range(4):
        raise ValueError("Expected a signal index from 0 through 3")
    _bits(row[5], 3)
    votes = []
    for pairs in row[:4]:
        _length(pairs, 3)
        for pair in pairs:
            _bits(pair, 2)
        votes.append(int(sum(a ^ b for a, b in pairs) >= 2))
    return votes


def _panel(targets, history):
    worlds = len(_TOOLS) * _WORLDS_PER_TOOL
    _length(targets, worlds)
    _length(history, worlds)
    groups = {
        "byTool": _TOOLS,
        "bySignal": _SIGNALS,
        "byForm": _FORMS,
        "byLanguage": _LANGS,
        "byEffectMajority": ("match", "oppose"),
        "byWiringMajority": ("match", "oppose"),
        "byConventionMajority": ("match", "oppose"),
        "byRole": ("0", "1"),
        "byLane": ("0", "1"),
    }
    groups = {name: {key: [] for key in keys} for name, keys in groups.items()}
    pairs = {key: [] for key in ("language", "wiring", "convention", "both")}
    roles, lanes, labels = [], [], []
    for world, (target, row) in enumerate(zip(targets, history, strict=True)):
        _bits(target, 4)
        votes = _majorities(row)
        matches = [
            "match" if a == b else "oppose" for a, b in zip(target, votes, strict=True)
        ]
        tool = _TOOLS[world // _WORLDS_PER_TOOL]
        for wf, cf, j in product(range(2), range(2), range(12)):
            i = len(labels)
            form = _FORMS[j % 6 // 2]
            role = j % 2 if form == "explicit" else (j % 2) ^ target[3] ^ cf
            lane = role ^ target[2] ^ wf
            roles.append(str(role))
            lanes.append(str(lane))
            labels.append(str(target[lane]))
            groups["byTool"][tool].append(i)
            groups["bySignal"][str(row[4])].append(i)
            groups["byForm"][form].append(i)
            groups["byLanguage"][_LANGS[j // 6]].append(i)
            groups["byRole"][str(role)].append(i)
            groups["byLane"][str(lane)].append(i)
            # Flipping W or C complements the corresponding old votes and
            # the truth, leaving their agreement unchanged.
            groups["byEffectMajority"][matches[lane]].append(i)
            groups["byWiringMajority"][matches[2]].append(i)
            groups["byConventionMajority"][matches[3]].append(i)
            if j < 6:
                pairs["language"].append((i, i + 6))
            if not wf:
                pairs["wiring"].append((i, i + 24))
                pairs["both"].append((i, i + (12 if cf else 36)))
            if not cf:
                pairs["convention"].append((i, i + 12))
    return ("".join(labels), "".join(roles), "".join(lanes), groups, pairs)


def _validate(actions, predictions, stats, n):
    _keys(actions, ARMS)
    _keys(predictions, ARMS)
    if type(stats) is not dict or type(stats.get("mechanism")) is not bool:
        raise ValueError("Missing private mechanism check")
    _keys(stats.get("brier"), ARMS)
    for arm in ARMS:
        s = actions[arm]
        if type(s) is not str or len(s) != n or set(s) - set("01234"):
            raise ValueError("Expected complete action stream")
        record = predictions[arm]
        _keys(record, _FIELDS)
        for stream in record.values():
            if type(stream) is not str or len(stream) != n or set(stream) - set("01"):
                raise ValueError("Expected complete binary stream")
        b = stats["brier"][arm]
        if type(b) is not float or not isfinite(b) or not 0 <= b <= 1:
            raise ValueError("Expected a finite Brier score in [0,1]")


def _hits(stream, target):
    return [a == b for a, b in zip(stream, target, strict=True)]


def _counts(indices, columns, action):
    counts = {k: sum(map(values.__getitem__, indices)) for k, values in columns.items()}
    counts["total"] = len(indices)
    counts["nondeferred"] = len(indices) - counts["deferred"]
    n = counts["nondeferred"]
    counts["nondeferredErrorRate"] = counts["nondeferredErrors"] / n if n else None
    selected = "".join(map(action.__getitem__, indices))
    counts["actions"] = {
        name: selected.count(str(i)) for i, name in enumerate(_ACTIONS)
    }
    return counts


def _bounds(counts):
    """Closure of possible losses within the four hard decision regions."""
    n = counts["total"]
    wrong = counts["nondeferredErrors"]
    right = counts["nondeferred"] - wrong
    held_right = counts["correct"] - right
    held_wrong = counts["deferred"] - held_right
    return {
        "lower": (9 * wrong + held_right + 4 * held_wrong) / (16 * n),
        "upper": (right + 16 * wrong + 4 * held_right + 9 * held_wrong) / (16 * n),
    }


def _pairs(indices, record, action, columns, labels):
    def changes(stream):
        return sum(stream[i] != stream[j] for i, j in indices)

    def both(key):
        stream = columns[key]
        return sum(stream[i] and stream[j] for i, j in indices)

    result = {
        "pairs": len(indices),
        "flips": changes(record["bits"]),
        "roleChanges": changes(record["role"]),
        "laneChanges": changes(record["lane"]),
        "actionChanges": changes(action),
        "priorChanges": changes(record["prior"]),
        "deferChanges": changes(record["defer"]),
        "bothCorrect": both("correct"),
        "bothPriorCorrect": both("priorCorrect"),
        "bothRoleCorrect": both("roleCorrect"),
        "bothLaneCorrect": both("laneCorrect"),
    }
    hits = columns["correct"]
    for key, change in (("opposite", True), ("same", False)):
        subset = [(i, j) for i, j in indices if (labels[i] != labels[j]) == change]
        result[key] = {
            "pairs": len(subset),
            "flips": sum(record["bits"][i] != record["bits"][j] for i, j in subset),
            "bothCorrect": sum(hits[i] and hits[j] for i, j in subset),
        }
    return result


def _score(panel, reference, record, action, brier):
    labels, roles, lanes, groups, pairs = panel
    hits = _hits(record["bits"], labels)
    prior = _hits(record["prior"], labels)
    held = [x == "1" for x in record["defer"]]
    columns = {
        "correct": hits,
        "priorCorrect": prior,
        "deferred": held,
        "nondeferredErrors": [not x and not d for x, d in zip(hits, held, strict=True)],
        "roleCorrect": _hits(record["role"], roles),
        "laneCorrect": _hits(record["lane"], lanes),
        "wrongToCorrect": [not p and x for p, x in zip(prior, hits, strict=True)],
        "correctToWrong": [p and not x for p, x in zip(prior, hits, strict=True)],
        "fixedByInternal": [a and not x for a, x in zip(reference, hits, strict=True)],
        "lostByInternal": [not a and x for a, x in zip(reference, hits, strict=True)],
    }
    counts = _counts(range(len(labels)), columns, action)
    bounds = _bounds(counts)
    if not bounds["lower"] - 1e-12 <= brier <= bounds["upper"] + 1e-12:
        raise ValueError("Brier score incompatible with hard decisions and deferrals")
    grouped = {
        name: {key: _counts(indices, columns, action) for key, indices in group.items()}
        for name, group in groups.items()
    }
    by_pair = {
        name: _pairs(indices, record, action, columns, labels)
        for name, indices in pairs.items()
    }
    # Gaps always compare internal minus this arm. Exclude one complete
    # 48-row world or one whole tool, never one translation or one flip.
    gap = counts["fixedByInternal"] - counts["lostByInternal"]
    world_out = min(
        gap
        - sum(reference[i : i + _ROWS_PER_WORLD])
        + sum(hits[i : i + _ROWS_PER_WORLD])
        for i in range(0, len(labels), _ROWS_PER_WORLD)
    )
    tool_out = min(
        gap - cell["fixedByInternal"] + cell["lostByInternal"]
        for cell in grouped["byTool"].values()
    )
    return {
        **counts,
        **grouped,
        "pairs": by_pair,
        "pairedCorrect": by_pair["language"]["bothCorrect"],
        "brier": brier,
        "brierRange": bounds,
        "internalGap": gap,
        "minWorldOutGap": world_out,
        "minToolOutGap": tool_out,
    }


def _seed(panel, actions, predictions, stats):
    _validate(actions, predictions, stats, len(panel[0]))
    reference = _hits(predictions["internal"]["bits"], panel[0])
    brier = stats["brier"]
    scores = {
        arm: _score(panel, reference, predictions[arm], actions[arm], brier[arm])
        for arm in ARMS
    }

    criteria = {
        "privateMechanism": stats["mechanism"],
        "wiringRoleStable": scores["internal"]["pairs"]["wiring"]["roleChanges"] == 0,
        "foldedDecisions": actions["folded"] == actions["internal"]
        and all(
            predictions["folded"][field] == predictions["internal"][field]
            for field in ("bits", "defer")
        ),
    }
    for arm in ("restored", "nuisance"):
        criteria[arm] = (
            predictions[arm] == predictions["internal"]
            and actions[arm] == actions["internal"]
            and brier[arm] == brier["internal"]
        )

    def roles(arm, form):
        return scores[arm]["byForm"][form]["roleCorrect"]

    early = all(
        roles("internal", form) > roles(other, form)
        for form in ("alias", "correction")
        for other in ("direct", "constant")
    ) and roles("internal", "explicit") >= roles("direct", "explicit")
    accuracy = {}
    for arm in CONTROLS:
        gaps = {
            key: scores[arm][key]
            for key in ("internalGap", "minWorldOutGap", "minToolOutGap")
        }
        accuracy[arm] = {**gaps, "strict": min(gaps.values()) > 0}
    return {
        "scores": scores,
        "criteria": criteria,
        "mechanism": all(criteria.values()),
        "strictAccuracy": all(row["strict"] for row in accuracy.values()),
        "earlyCueAdvantage": early,
        "accuracyByControl": accuracy,
    }


def grade(targets, history, choices, predictions, stats):
    """Return only aggregate numeric, boolean and null leaves for both seeds."""
    panel = _panel(targets, history)
    for obj in (choices, predictions, stats):
        _keys(obj, SEEDS)
    seeds = {s: _seed(panel, choices[s], predictions[s], stats[s]) for s in SEEDS}
    return {
        "worlds": len(targets),
        "rows": len(panel[0]),
        "seeds": seeds,
        **{
            field: all(seed[field] for seed in seeds.values())
            for field in ("mechanism", "strictAccuracy", "earlyCueAdvantage")
        },
    }
