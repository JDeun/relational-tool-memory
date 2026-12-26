"""CLEAT private intervention grading. Only flags(summary) is public."""

from collections import Counter, defaultdict

import rtm_repair_memodaydory_luff_grade as luff

ARMS = (*luff.ARMS, "single", "branch", "channel", "diff", "marginal")
ROWS = 1024
METRICS = luff.METRICS
GROUPS = (*luff.GROUPS, "mode", "t")


def _check(targets, probes):
    meta, calls, forced = targets["meta"], targets["calls"], probes["probes"]
    if any(len(panel) != ROWS for panel in (meta, calls, forced)):
        raise ValueError("Wrong CLEAT panel size")
    seen, contexts, cases = set(), {}, {}
    measured, observed = [], []
    for row, action, probe in zip(meta, calls, forced, strict=True):
        if (
            len(row) != 10
            or type(row[0]) is not int
            or row[0] not in range(16)
            or not all(map(luff._bit, row[1:]))
        ):
            raise ValueError("Invalid CLEAT scenario")
        t, x, _, _, _, _, _, role, p, now = row
        key = tuple(row[:7])
        if key in seen or contexts.setdefault(t, (role, p)) != (role, p):
            raise ValueError("Duplicate row or inconsistent metadata")
        seen.add(key)
        y, signal = luff._change(action), luff._change(probe)
        if y != (x ^ (1 - now)):
            raise ValueError("Invalid measured response")
        case = (now, action, probe)
        if cases.setdefault(key[:5], case) != case:
            raise ValueError("Inconsistent scenario across variants")
        measured.append(y)
        observed.append(signal)
    drift, errors = Counter(), Counter()
    for (t, *_), (now, _, probe) in cases.items():
        u = contexts[t][1] ^ now
        drift[t] += u
        errors[t] += u ^ luff._change(probe)
    if any(drift[t] not in (2, 6) or errors[t] != 4 for t in contexts):
        raise ValueError("Unexpected change or instrument counts")
    weak = {t: int(drift[t] == 6) for t in contexts}
    traits = {t: (*contexts[t], weak[t]) for t in contexts}
    for mode in (0, 1):
        if len({traits[t] for t in range(mode, 16, 2)}) != 8:
            raise ValueError("Wrong within-mode balance")
    for t in range(0, 16, 2):
        if traits[t + 1] != tuple(1 - v for v in traits[t]):
            raise ValueError("Device modes are not complementary")
    return meta, measured, observed, weak


def _decisions(pred, observed, low):
    """No labels or true priors are available to the routing step."""
    n = len(observed)
    bits, flip, asks = (luff._parse(pred[k], n) for k in ("bits", "flip", "ask"))
    switched = [int(a != b) for a, b in zip(bits, flip, strict=True)]
    if asks != [a & b for a, b in zip(low, switched, strict=True)]:
        raise ValueError("Must commit the weak and switched rule before checking")
    # The instrument reports drift itself, not the new polarity.
    always = [flip[i] if z else bits[i] for i, z in enumerate(observed)]
    after = [always[i] if ask else bits[i] for i, ask in enumerate(asks)]
    return bits, switched, asks, always, after


def _evaluate(pred, meta, measured, observed, weak, estimates):
    role, prior, low = estimates
    bits, switched, asks, always, after = _decisions(pred, observed, low)
    results = defaultdict(list)
    for i, (row, y) in enumerate(zip(meta, measured, strict=True)):
        t, x, _, _, _, _, _, r, p, _ = row
        for name, value in (
            ("past", bits[i] == (x ^ (1 - p))),
            ("actual", bits[i] == y),
            ("after", after[i] == y),
            ("always", always[i] == y),
            ("asks", asks[i]),
            ("flipped", switched[i]),
            ("usedFlip", asks[i] and observed[i]),
            ("roleCorrect", role[i] == r),
            ("priorCorrect", prior[i] == p),
            ("weakCorrect", low[i] == weak[t]),
            ("fixedByAsk", bits[i] != y and after[i] == y),
            ("lostByAsk", bits[i] == y and after[i] != y),
        ):
            results[name].append(int(value))
    return dict(results)


def _groups(meta, observed, weak):
    situations, pairs, orders, groups = luff._groups(meta, observed, weak)
    for name in ("tool", "mode", "t", "probeError"):
        groups[name] = defaultdict(list)
    modes = defaultdict(dict)
    for i, row in enumerate(meta):
        t, x, other, neg, fix, front, ko, r, p, now = row
        device, mode = divmod(t, 2)
        for name, value in (
            ("tool", device),
            ("mode", mode),
            ("t", t),
            ("probeError", observed[i] ^ p ^ now),
        ):
            groups[name][str(value)].append(i)
        # A and B refer to physical slots, not to the current active role.
        a, b = (other, x) if r else (x, other)
        key = (device, a, b, neg, fix, front, ko)
        if mode in modes[key]:
            raise ValueError("Duplicate mode")
        modes[key][mode] = i
    if any(len(pair) != 2 for pair in modes.values()):
        raise ValueError("Missing matched mode")
    mode_pairs = {key: (pair[0], pair[1]) for key, pair in modes.items()}
    role_pairs = {key: pair for key, pair in mode_pairs.items() if key[1] != key[2]}
    return situations, pairs, orders, groups, mode_pairs, role_pairs


def _score(meta, measured, observed, weak, predictions):
    if set(predictions) != set(ARMS):
        raise ValueError("Unexpected CLEAT arms")
    situations, pairs, orders, groups, mode_pairs, role_pairs = _groups(
        meta, observed, weak
    )
    equal_pairs = {key: pair for key, pair in mode_pairs.items() if key[1] == key[2]}
    estimates = None
    decisions = {}
    arms = {}
    for arm in ARMS:
        pred = predictions[arm]
        reported = tuple(
            luff._parse(pred[k], len(meta), history=True)
            for k in ("role", "prior", "weak")
        )
        if estimates is not None and estimates != reported:
            raise ValueError("Expected shared history estimates")
        estimates = reported
        result = _evaluate(pred, meta, measured, observed, weak, estimates)
        decisions[arm] = result
        arms[arm] = {
            **luff._counts(result, range(len(meta))),
            "languagePairs": luff._complete(result, pairs),
            "allFour": luff._complete(result, situations),
            "modePairs": luff._complete(result, mode_pairs),
            "rolePairs": luff._complete(result, role_pairs),
            "equalPairs": luff._complete(result, equal_pairs),
            # The desired change in prediction equals the change of the
            # truth bits exactly when the two correctness bits agree.
            "modeFlipWhenEqual": all(
                result["past"][a] == result["past"][b] for a, b in equal_pairs.values()
            ),
            "modeSameWhenDifferent": all(
                result["past"][a] == result["past"][b] for a, b in role_pairs.values()
            ),
            "sameOrder": {
                k: sum(result[k][a] == result[k][b] for a, b in orders.values())
                for k in ("actual", "after", "always", "asks")
            },
            "groups": {
                k: {v: luff._counts(result, idx) for v, idx in levels.items()}
                for k, levels in groups.items()
            },
        }
    return {
        "rows": len(meta),
        "situations": len(situations),
        "languagePairs": len(pairs),
        "orderPairs": len(orders),
        "modePairs": len(mode_pairs),
        "rolePairs": len(role_pairs),
        "arms": arms,
        "vs": {
            arm: luff._compare(
                decisions["internal"], decisions[arm], situations, groups
            )
            for arm in ARMS[1:]
        },
    }


def grade(targets, probes, predictions):
    """Return private aggregate scores, keeping mode pairings inside the grader."""
    return _score(*_check(targets, probes), predictions)


def flags(summary):
    """Extend the LUFF gates to all CLEAT arms without releasing counts."""
    out = luff.flags(summary)
    arms = summary["arms"]
    internal = arms["internal"]
    controls = ARMS[1:]
    for arm in ARMS[len(luff.ARMS) :]:
        for metric in METRICS:
            out[f"{metric}Better_{arm}"] = internal[metric] > arms[arm][metric]
        out[f"fewerAsks_{arm}"] = internal["asks"] < arms[arm]["asks"]
    for metric in METRICS:
        comparisons = [summary["vs"][arm][metric] for arm in controls]
        for label, key in (("Pairs", "languagePairs"), ("Four", "allFour")):
            out[metric + label + "All"] = all(
                internal[key][metric] > arms[c][key][metric] for c in controls
            )
        if metric != "past":
            for label in ("Situation", "Tool"):
                out[metric + "Leave" + label + "All"] = all(
                    c["leave" + label + "Min"] > 0 for c in comparisons
                )
        out[metric + "NoConflictLossAll"] = all(
            c["groups"]["conflict"]["1"]["net"] >= 0 for c in comparisons
        )
        for label, keys in (("Tool", ("tool",)), ("Type", GROUPS[1:])):
            out[metric + "No" + label + "LossAll"] = all(
                level["net"] >= 0
                for c in comparisons
                for k in keys
                for level in c["groups"][k].values()
            )
    for label, key in (
        ("ModePairs", "modePairs"),
        ("RolePairs", "rolePairs"),
        ("EqualPairs", "equalPairs"),
    ):
        for arm in controls:
            out[f"past{label}Better_{arm}"] = (
                internal[key]["past"] > arms[arm][key]["past"]
            )
        out[f"past{label}All"] = all(
            out[f"past{label}Better_{arm}"] for arm in controls
        )
    for key in ("modeFlipWhenEqual", "modeSameWhenDifferent"):
        out[key] = internal[key]
    return out
