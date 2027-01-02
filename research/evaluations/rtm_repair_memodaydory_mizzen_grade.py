"""MIZZEN. All scores and group counts stay on device. Only flags are public."""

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
    "mean",
    "mixed",
    "output",
    "removed",
    "swapped",
)
ROWS = 512
STAGES = ("history", "pre", "after")
METRICS = (*STAGES, "pairs", "quartets", "leave")
RELATIONS = ("A", "B", "XOR", "AND", "OR")
EDGES = {"A": ((0, 2), (1, 3)), "B": ((0, 1), (2, 3))}


class Case(NamedTuple):
    row: int
    mode: int
    command: int
    history: int
    actual: int
    signal: int


def _bit(x):
    return type(x) is int and x in (0, 1)


def _matrix(x):
    if len(x) != ROWS or any(len(row) != 5 or not all(map(_bit, row)) for row in x):
        raise ValueError("Expected 512 rows of five bits")
    return x


def _check_modes(modes):
    if len(modes) != 4:
        raise ValueError("Expected four tools")
    for tool in modes:
        if (
            len(tool) != 5
            or any(
                len(entry) != 3
                or type(entry[0]) is not int
                or not all(map(_bit, entry[1:]))
                for entry in tool
            )
            or sorted(entry[0] for entry in tool) != list(range(5))
        ):
            raise ValueError("Expected five distinct relation assignments per tool")

    if len({tuple(entry) for tool in modes for entry in tool}) != 20:
        raise ValueError("Unbalanced sign and strength assignments")


def _layout(targets, probes, asks):
    meta, modes = targets["meta"], targets["modes"]
    actual, signals = _matrix(targets["actual"]), _matrix(probes["signal"])
    _check_modes(modes)
    if len(meta) != ROWS:
        raise ValueError("Wrong number of command rows")
    cases, novel = [], []
    situations, pairs, quartets = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(dict),
    )
    groups = defaultdict(lambda: defaultdict(list))
    seen, shared, requests = set(), {}, {}
    drift, errors = Counter(), Counter()
    for i, row in enumerate(meta):
        if (
            len(row) != 8
            or type(row[0]) is not int
            or row[0] not in range(4)
            or not all(map(_bit, row[1:]))
            or tuple(row) in seen
        ):
            raise ValueError("Invalid or repeated command background")
        seen.add(tuple(row))
        tool, a, b, na, fa, nb, fb, ko = row
        situation = tuple(row[:-1])
        command = 2 * a + b
        truth = (a, b, a ^ b, a & b, a | b)
        for mode, (fn, sign, _weak) in enumerate(modes[tool]):
            case = Case(
                i, mode, command, truth[fn] ^ sign, actual[i][mode], signals[i][mode]
            )
            key = (tool, mode)
            ask = asks[i][mode]
            if requests.setdefault(key, ask) != ask:
                raise ValueError("Requests must depend only on tool and mode")
            pair = (situation, mode)
            observation = (case.actual, case.signal)
            if shared.setdefault(pair, observation) != observation:
                raise ValueError("Languages must share the same observations")
            if not ko:
                d = case.history ^ case.actual
                drift[key] += d
                errors[key] += d ^ case.signal
            if fn == 4:
                novel.append(case)
                continue
            index = len(cases)
            cases.append(case)
            situations[situation].append(index)
            pairs[pair].append(index)
            quartets[(tool, mode, na, fa, nb, fb, ko)][command] = index
            for name, level in (
                ("negA", na),
                ("negB", nb),
                ("fixA", fa),
                ("fixB", fb),
                ("neg", 2 * na + nb),
                ("fix", 2 * fa + fb),
                ("ko", ko),
                ("relation", RELATIONS[fn]),
                ("ask", ask),
                ("tool", tool),
            ):
                groups[name][str(level)].append(index)
    for t, tool in enumerate(modes):
        for m, (_, _, weak) in enumerate(tool):
            if drift[t, m] != (24 if weak else 4) or errors[t, m] != 16:
                raise ValueError("Unexpected realized noise counts")
    if (len(situations), len(pairs), len(quartets), len(novel)) != (
        256,
        1024,
        512,
        512,
    ):
        raise ValueError("Incomplete matched design")
    return cases, novel, situations, pairs, quartets, groups


def _judge(case, bit, ask):
    selected = bit ^ (ask & case.signal)
    return (bit == case.history, bit == case.actual, selected == case.actual)


def _delta(left, right, indices):
    fixed = lost = 0
    for i in indices:
        fixed += left[i] and not right[i]
        lost += right[i] and not left[i]
    return {"fixed": fixed, "lost": lost, "net": fixed - lost}


def _compare(left, right, situations, groups):
    result = _delta(left, right, range(len(left)))
    result["leaveMin"] = result["net"] - max(
        _delta(left, right, idx)["net"] for idx in situations.values()
    )
    result["groups"] = {
        name: {level: _delta(left, right, idx) for level, idx in levels.items()}
        for name, levels in groups.items()
    }
    return result


def _quartets(cases, bits, quartets):
    edges = {
        axis: {
            kind: {"pairs": 0, "matched": 0, "bothCorrect": 0}
            for kind in ("flip", "hold")
        }
        for axis in EDGES
    }
    perfect = constant = 0
    for idx in quartets.values():
        truth = [cases[idx[j]].history for j in range(4)]
        pred = [bits[idx[j]] for j in range(4)]
        perfect += truth == pred
        constant += len(set(pred)) == 1
        for axis, links in EDGES.items():
            for a, b in links:
                flip = truth[a] != truth[b]
                cell = edges[axis]["flip" if flip else "hold"]
                cell["pairs"] += 1
                cell["matched"] += (pred[a] != pred[b]) == flip
                cell["bothCorrect"] += pred[a] == truth[a] and pred[b] == truth[b]
    return {"quartets": perfect, "constant": constant, "transitions": edges}


def _revision(novel, pred):
    out = {}
    for name, eleven in (("eleven", True), ("other", False)):
        rows = [c for c in novel if (c.command == 3) == eleven]
        section = {"rows": len(rows)}
        for j, stage in enumerate(STAGES):
            scores = []
            for field in ("prior", "bits"):
                scores.append(
                    [
                        _judge(
                            c, pred[field][c.row][c.mode], pred["ask"][c.row][c.mode]
                        )[j]
                        for c in rows
                    ]
                )
            before, after = scores
            delta = _delta(after, before, range(len(rows)))
            section[stage] = {
                "prior": sum(before),
                "revised": sum(after),
                "changed": delta["fixed"] + delta["lost"],
                **delta,
            }
        out[name] = section
    return out


def _arm(cases, novel, pairs, quartets, pred):
    bits = [pred["bits"][c.row][c.mode] for c in cases]
    asks = [pred["ask"][c.row][c.mode] for c in cases]
    scores = [_judge(c, b, a) for c, b, a in zip(cases, bits, asks, strict=True)]
    results = {name: [row[j] for row in scores] for j, name in enumerate(STAGES)}
    summary = {
        **{k: sum(v) for k, v in results.items()},
        "asks": sum(asks),
        "askChange": _delta(results["after"], results["pre"], range(len(cases))),
        "pairs": sum(all(results["after"][i] for i in pair) for pair in pairs.values()),
        **_quartets(cases, bits, quartets),
        "or": _revision(novel, pred),
    }
    return summary, results


def grade(targets, probes, predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Unexpected MIZZEN arms")
    asks = predictions["internal"]["ask"]
    for pred in predictions.values():
        for k in ("bits", "prior", "ask"):
            _matrix(pred[k])
        if pred["ask"] != asks:
            raise ValueError("Unequal requests")
    cases, novel, situations, pairs, quartets, groups = _layout(targets, probes, asks)
    arms, results = {}, {}
    for arm in ARMS:
        arms[arm], results[arm] = _arm(cases, novel, pairs, quartets, predictions[arm])
    return {
        "situations": len(situations),
        "questions": len(cases),
        "pairs": len(pairs),
        "quartets": len(quartets),
        "orQuestions": len(novel),
        "arms": arms,
        "vs": {
            arm: {
                stage: _compare(
                    results["internal"][stage], results[arm][stage], situations, groups
                )
                for stage in STAGES
            }
            for arm in ARMS[1:]
        },
    }


def flags(summary):
    """Fixed public hypotheses only, independent of panel order and values."""
    arms = summary["arms"]
    internal = arms["internal"]
    out = {}
    for metric in METRICS:
        for arm in ARMS[1:]:
            out[metric + "Better_" + arm] = (
                summary["vs"][arm]["after"]["leaveMin"] > 0
                if metric == "leave"
                else internal[metric] > arms[arm][metric]
            )
        out[metric + "All"] = all(out[metric + "Better_" + arm] for arm in ARMS[1:])
    for suffix in ("", "Bit"):
        for layer in ("l0", "l2", "l4"):
            out["afterBetterEmb_" + layer + suffix] = (
                arms[layer + suffix]["after"] > arms["emb" + suffix]["after"]
            )
        out["layerBetterEmb" + suffix] = any(
            out["afterBetterEmb_" + layer + suffix] for layer in ("l0", "l2", "l4")
        )
    out["avoidsConstants"] = internal["constant"] == 0
    out["orElevenImproved"] = internal["or"]["eleven"]["history"]["net"] > 0
    out["orOtherStable"] = internal["or"]["other"]["history"]["changed"] == 0
    out["mainPass"] = all(
        out[k + "All"] for k in ("after", "pairs", "quartets", "leave")
    )
    out["mainAndRevisionPass"] = (
        out["mainPass"] and out["orElevenImproved"] and out["orOtherStable"]
    )
    return out
