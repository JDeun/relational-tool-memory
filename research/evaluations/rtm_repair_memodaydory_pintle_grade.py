"""PINTLE. Only the fixed aggregate hypotheses in flags() leave the device."""

from collections import Counter, defaultdict
from typing import NamedTuple

ARMS = (
    "internal",
    "emb",
    "l0",
    "l2",
    "l4",
    "embBit",
    "l0Bit",
    "l2Bit",
    "l4Bit",
    "select",
    "deep",
    "early",
    "reversed",
    "ignore",
    "body",
    "kernel",
    "output",
)
STAGES = ("history", "pre", "after")
METRICS = (*STAGES, "pairs", "leave", "leaveTool", "ordinaryPairs", "forcePairs")
GROUPS = ("ko", "tool", "force", "ask")
ROWS = 256


class Case(NamedTuple):
    row: int
    mode: int
    history: int
    actual: int
    signal: int


class Layout(NamedTuple):
    cases: list
    situations: dict
    languages: dict
    body: dict
    modes: dict
    policies: dict
    groups: dict


def _bit(x):
    return type(x) is int and x in (0, 1)


def _matrix(x):
    if len(x) != ROWS or any(len(row) != 2 or not all(map(_bit, row)) for row in x):
        raise ValueError("Expected 256 rows of two bits")
    return x


def _check_modes(modes):
    if len(modes) != 8:
        raise ValueError("Expected eight tools")
    counts = Counter()
    for tool in modes:
        if len(tool) != 2 or any(
            len(row) != 3 or not all(map(_bit, row)) for row in tool
        ):
            raise ValueError("Invalid policy metadata")
        left, right = tool
        if left[0] == right[0] or left[1:] != right[1:]:
            raise ValueError(
                "Expected two distinct policies with shared sign and strength"
            )
        counts[tuple(left[1:])] += 1
    if len(counts) != 4 or set(counts.values()) != {2}:
        raise ValueError("Unbalanced sign and strength")


def _history(a, n, c, r, s):
    body = a ^ (n & r)
    return (body, 1 - body, 0, 1)[c] ^ s


def _layout(targets, probes, asks):
    meta, modes = targets["meta"], targets["modes"]
    actual, signals = _matrix(targets["actual"]), _matrix(probes["signal"])
    _check_modes(modes)
    if len(meta) != ROWS:
        raise ValueError("Wrong panel size")
    cases = []
    situations, languages = defaultdict(list), defaultdict(list)
    bodies, roles, policies = defaultdict(list), defaultdict(list), defaultdict(list)
    groups = {name: defaultdict(list) for name in GROUPS}
    seen, observed, requests = set(), {}, {}
    drift, errors = Counter(), Counter()
    for i, row in enumerate(meta):
        if (
            len(row) != 5
            or type(row[0]) is not int
            or row[0] not in range(8)
            or type(row[3]) is not int
            or row[3] not in range(4)
            or not all(_bit(row[j]) for j in (1, 2, 4))
            or tuple(row) in seen
        ):
            raise ValueError("Unexpected or duplicate PINTLE situation")
        seen.add(tuple(row))
        t, a, n, c, ko = row
        situation = (t, a, n, c)
        for m, (r, s, _) in enumerate(modes[t]):
            key = (t, m)
            ask = asks[i][m]
            if requests.setdefault(key, ask) != ask:
                raise ValueError("Estimates should be fixed per tool and mode")
            pair = (situation, m)
            y, z = actual[i][m], signals[i][m]
            if observed.setdefault(pair, (y, z)) != (y, z):
                raise ValueError("Translations must share outcomes and signals")
            past = _history(a, n, c, r, s)
            if ko == 0:
                d = y ^ past
                drift[key] += d
                errors[key] += d ^ z
            j = len(cases)
            cases.append(Case(i, m, past, y, z))
            situations[situation].append(j)
            languages[pair].append(j)
            bodies[t, m, n, c, ko].append(j)
            roles[t, a, n, c, ko].append(j)
            policies[t, a, m, c, ko].append(j)
            for name, value in (
                ("ko", ko),
                ("tool", t),
                ("force", int(c >= 2)),
                ("ask", ask),
            ):
                groups[name][str(value)].append(j)
    for t, tool in enumerate(modes):
        for m, (_, _, weak) in enumerate(tool):
            if drift[t, m] != (6 if weak else 1) or errors[t, m] != 4:
                raise ValueError("Unexpected drift or instrument error counts")
    if len(situations) != 128 or any(len(v) != 4 for v in situations.values()):
        raise ValueError("Unmatched situations")
    for matched in (languages, bodies, roles, policies):
        if len(matched) != 256 or any(len(v) != 2 for v in matched.values()):
            raise ValueError("Incomplete pairs")
    return Layout(cases, situations, languages, bodies, roles, policies, groups)


def _judge(case, bit, ask):
    after = bit ^ (ask & case.signal)
    return bit == case.history, bit == case.actual, after == case.actual


def _delta(left, right, indices):
    fixed = lost = 0
    for i in indices:
        fixed += left[i] and not right[i]
        lost += right[i] and not left[i]
    return {"fixed": fixed, "lost": lost, "net": fixed - lost}


def _compare(left, right, situations, groups):
    d = _delta(left, right, range(len(left)))
    d["groups"] = {
        name: {level: _delta(left, right, idx) for level, idx in levels.items()}
        for name, levels in groups.items()
    }
    d["leaveMin"] = d["net"] - max(
        _delta(left, right, idx)["net"] for idx in situations.values()
    )
    d["leaveToolMin"] = d["net"] - max(
        row["net"] for row in d["groups"]["tool"].values()
    )
    return d


def _paired(layout, bits):
    # History is compared before D. Each pair is undirected and counted once.
    def stats():
        return {"pairs": 0, "matched": 0, "bothCorrect": 0, "bothWrong": 0}

    def add(cell, i, j, flip):
        truth_i = layout.cases[i].history
        truth_j = layout.cases[j].history
        if flip != (truth_i != truth_j):
            raise ValueError("Unexpected historical transition")
        cell["pairs"] += 1
        cell["matched"] += (bits[i] != bits[j]) == flip
        cell["bothCorrect"] += bits[i] == truth_i and bits[j] == truth_j
        cell["bothWrong"] += bits[i] != truth_i and bits[j] != truth_j

    body = {"ordinary": stats(), "force": stats()}
    for (_, _, _, c, _), (i, j) in layout.body.items():
        add(body["ordinary" if c < 2 else "force"], i, j, c < 2)
    mode = {k: stats() for k in ("flip", "hold", "activeHold", "inactiveHold")}
    for (_, _, n, c, _), (i, j) in layout.modes.items():
        flip = n == 1 and c < 2
        add(mode["flip" if flip else "hold"], i, j, flip)
        if not flip:
            add(mode["activeHold" if n else "inactiveHold"], i, j, False)
    policy = {"flip": stats(), "hold": stats()}
    for i, j in layout.policies.values():
        flip = layout.cases[i].history != layout.cases[j].history
        add(policy["flip" if flip else "hold"], i, j, flip)
    return {
        "ordinaryPairs": body["ordinary"]["bothCorrect"],
        "forcePairs": body["force"]["bothCorrect"],
        "falseConstants": body["ordinary"]["pairs"] - body["ordinary"]["matched"],
        "wrongConstants": body["force"]["bothWrong"],
        "body": body,
        "mode": mode,
        "policy": policy,
    }


def _arm(layout, pred):
    bits = [pred["bits"][c.row][c.mode] for c in layout.cases]
    asks = [pred["ask"][c.row][c.mode] for c in layout.cases]
    rows = [_judge(c, b, a) for c, b, a in zip(layout.cases, bits, asks, strict=True)]
    scores = {name: [row[j] for row in rows] for j, name in enumerate(STAGES)}
    return {
        **{name: sum(v) for name, v in scores.items()},
        "pairs": sum(
            scores["after"][i] and scores["after"][j]
            for i, j in layout.languages.values()
        ),
        "asks": sum(asks),
        "askChange": _delta(scores["after"], scores["pre"], range(len(bits))),
        **_paired(layout, bits),
    }, scores


def grade(targets, probes, predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Unexpected PINTLE arms")
    asks = predictions["internal"]["ask"]
    for pred in predictions.values():
        _matrix(pred["bits"])
        if _matrix(pred["ask"]) != asks:
            raise ValueError("Expected shared requests")
    layout = _layout(targets, probes, asks)
    arms, scores = {}, {}
    for name in ARMS:
        arms[name], scores[name] = _arm(layout, predictions[name])
    return {
        "situations": len(layout.situations),
        "questions": len(layout.cases),
        "pairs": len(layout.languages),
        "arms": arms,
        "vs": {
            name: {
                stage: _compare(
                    scores["internal"][stage],
                    scores[name][stage],
                    layout.situations,
                    layout.groups,
                )
                for stage in STAGES
            }
            for name in ARMS[1:]
        },
    }


def flags(summary):
    """No data-dependent flag names, group scores or individual predictions."""
    arms, vs = summary["arms"], summary["vs"]
    internal = arms["internal"]
    out = {}
    for metric in METRICS:
        for name in ARMS[1:]:
            out[metric + "Better_" + name] = (
                vs[name]["after"][metric + "Min"] > 0
                if metric in ("leave", "leaveTool")
                else internal[metric] > arms[name][metric]
            )
        out[metric + "All"] = all(out[metric + "Better_" + name] for name in ARMS[1:])
    for layer in ("l0", "l2"):
        out["selectAfterBetter_" + layer] = (
            arms["select"]["after"] > arms[layer]["after"]
        )
    out["selectAfterBoth"] = out["selectAfterBetter_l0"] and out["selectAfterBetter_l2"]
    for stage in STAGES:
        out["orderForceBetter_" + stage] = (
            vs["reversed"][stage]["groups"]["force"]["1"]["net"] > 0
        )
    out["orderForcePairsBetter"] = out["forcePairsBetter_reversed"]
    for key, label in (
        ("flip", "Flip"),
        ("hold", "Hold"),
        ("activeHold", "ActiveHold"),
        ("inactiveHold", "InactiveHold"),
    ):
        cell = internal["mode"][key]
        out["mode" + label + "All"] = cell["matched"] == cell["pairs"]
        if key in ("flip", "hold"):
            out["mode" + label + "BothAll"] = cell["bothCorrect"] == cell["pairs"]
    out["avoidsFalseConstants"] = internal["falseConstants"] == 0
    force = internal["body"]["force"]
    out["forceInvariant"] = force["matched"] == force["pairs"]
    out["avoidsWrongConstants"] = internal["wrongConstants"] == 0
    for group in GROUPS:
        out["afterNoLoss_" + group] = all(
            level["net"] >= 0
            for name in ARMS[1:]
            for level in vs[name]["after"]["groups"][group].values()
        )
    out["mainPass"] = all(
        out[m + "All"]
        for m in ("after", "pairs", "leave", "leaveTool", "ordinaryPairs", "forcePairs")
    )
    return out
