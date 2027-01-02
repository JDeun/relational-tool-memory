"""REDSTART. Paired comparisons on each arm's own requested signal.

Only verdicts leave this audit. A fix favors the first arm, a loss favors
the second. Empty subsets certify neither a win nor a tie.
"""

PAIRS = (
    ("internal", "full"),
    ("internal", "plain"),
    ("full", "fullPlain"),
    ("internal", "offNext"),
    ("full", "removed"),
    ("internal", "hidden"),
    ("full", "nativeSwap"),
    ("internal", "group"),
    ("internal", "context"),
    ("full", "context"),
    ("context", "isolated"),
    ("context", "position"),
    ("context", "masked"),
    ("masked", "position"),
    ("position", "isolated"),
    ("context", "hybrid"),
    ("context", "wordPrior"),
    ("context", "wordPaired"),
    ("internal", "independent"),
    ("internal", "dependent"),
)
PANELS = ("all", "ending")
GROUPS = ("all", "same", "different")
METRICS = ("nonempty", "fixed", "lost", "better", "equal")
LOCKED = (("internal", "offNext", "hidden"), ("full", "removed", "nativeSwap"))
ARMS = tuple(sorted({a for k in PAIRS for a in k}))
FLAGS = {
    f"{left}_vs_{right}_{panel}_{group}_{metric}"
    for left, right in PAIRS
    for panel in PANELS
    for group in GROUPS
    for metric in METRICS
}


def _selected(table, i, mode, signal):
    """Return the physical action and the answer under its own response."""
    passive = signal[0]
    actions = table["action"][i][mode]
    answers = table["bits"][i][mode]
    if len(actions) != 2 or len(answers) != 2 or len(answers[passive]) != 2:
        raise ValueError("Expected two passive and two response branches")
    action = actions[passive]
    if type(action) is not int or not 0 <= action < 4:
        raise ValueError("Invalid inspection index")
    # Skip does not inspect a second signal, even when passive was 1.
    reply = signal[action] if action else 0
    answer = answers[passive][reply]
    if answer not in (0, 1):
        raise ValueError("Expected binary prediction")
    return action, answer


def _check_selected(selected):
    for group in LOCKED:
        if len({selected[k][0] for k in group}) != 1:
            raise ValueError("Matched readers selected different inspections")


def cross(pred, probes, targets):
    """Match physical rows across the four wording panels and two modes."""
    signals = probes["signal"]
    actual = targets["actual"]
    n = len(signals)
    if (
        not n
        or len(actual) != n
        or any(len(s) != 2 or len(y) != 2 for s, y in zip(signals, actual, strict=True))
    ):
        raise ValueError("Expected a matched nonempty two-mode panel")
    for name in ARMS:
        for field in ("action", "bits"):
            rows = pred[name][field]
            if len(rows) != 4 * n or any(len(row) != 2 for row in rows):
                raise ValueError("Expected four matched wording blocks")
    counts = {
        (left, right, panel, group): [0, 0, 0]
        for left, right in PAIRS
        for panel in PANELS
        for group in GROUPS
    }
    for i in range(4 * n):
        panels = PANELS if i >= 3 * n else PANELS[:1]
        for mode in (0, 1):
            signal = signals[i % n][mode]
            target = actual[i % n][mode]
            if (
                len(signal) != 4
                or any(bit not in (0, 1) for bit in signal)
                or target not in (0, 1)
            ):
                raise ValueError("Expected binary device observations")
            selected = {name: _selected(pred[name], i, mode, signal) for name in ARMS}
            _check_selected(selected)
            for left, right in PAIRS:
                action, answer = selected[left]
                other, baseline = selected[right]
                match = "same" if action == other else "different"
                fixed = answer == target and baseline != target
                lost = answer != target and baseline == target
                for panel in panels:
                    for group in ("all", match):
                        tally = counts[left, right, panel, group]
                        tally[0] += 1
                        tally[1] += int(fixed)
                        tally[2] += int(lost)
    result = {}
    for (left, right, panel, group), (size, fixed, lost) in counts.items():
        values = (
            size > 0,
            fixed > 0,
            lost > 0,
            fixed > lost,
            size > 0 and fixed == lost,
        )
        for metric, value in zip(METRICS, values, strict=True):
            result[f"{left}_vs_{right}_{panel}_{group}_{metric}"] = value
    if result.keys() != FLAGS or any(
        type(value) is not bool for value in result.values()
    ):
        raise ArithmeticError("Unexpected paired verdict schema")
    return result
