"""Route shuffled descriptions to native operations for separate one-reply scenarios."""

import numpy as np
import rtm_context_development as development
import rtm_context_native as native
import rtm_context_novel as novel
import rtm_context_trial as base

GROUPS = (development, native, novel)
COLUMNS = ("tool", "item", "name", "marker", "stage", "class", "raw", "clean")


def _catalog():
    tools = [(lib, name) for lib in GROUPS for name in lib.NAMES]
    if (
        tuple(len(lib.NAMES) for lib in GROUPS) != (16, 12, 12)
        or len({name for _, name in tools}) != 40
    ):
        raise ValueError("Unexpected tool release")
    return tools


def _routes(x, start, stop):
    notes, messages = np.asarray(x["notes"]), np.asarray(x["messages"])
    if notes.shape != (40, 4) or messages.shape != (40, 2):
        raise ValueError("Expected four descriptions and two diagnostics per tool")
    result = []
    for t, (lib, name) in enumerate(_catalog()[start:stop], start):
        pair = tuple(messages[t])
        if len(set(pair)) != 2 or any(
            not isinstance(s, str) or not s.strip() for s in pair
        ):
            raise ValueError("Ambiguous or empty diagnostic")
        route = {
            text: op for op, wordings in enumerate(lib.NOTES[name]) for text in wordings
        }
        if len(route) != 4 or set(notes[t]) != set(route):
            raise ValueError("Description does not match the registered tool")
        result.append([route[note] for note in notes[t]])
    ops = np.asarray(result, dtype=np.uint8)
    if not np.isin(ops, (0, 1)).all() or not (ops.sum(1) == 2).all():
        raise ValueError("Expected two descriptions of each operation")
    return ops


def validate(x):
    """Return operation indices in input display order, never message indices."""
    return _routes(x, 0, 40)


def _balanced(labels):
    if not (labels.sum(axis=1) == 2).all():
        raise ValueError("Expected two replies per diagnostic within each tool")
    return labels


def training(x):
    """Resolve only development labels from the pinned R5838 historical rows."""
    ops = _routes(x, 0, 16)
    rows = base.data.io.load(base.data.DEST, base.OLD)["rows"][:16]
    if rows.shape != (16, 2, 2, 7):
        raise ValueError("Invalid historical diagnostics")
    answers = np.empty((16, 4), dtype=bool)
    for t, (_, name) in enumerate(_catalog()[:16]):
        pair = np.asarray(x["messages"][t])
        history = rows[t]
        if (
            not (history[:, :, 0] == name).all()
            or not (history[:, :, 2] == ["True", "False"]).all()
            or not (history[:, :, 3] == ["1", "2"]).all()
            or not np.array_equal(history[0, :, -1], history[1, :, -1])
            or set(history[0, :, -1]) != set(pair)
        ):
            raise ValueError("Mismatched historical tool or diagnostic")
        answers[t] = history[0, ops[t], -1] == pair[0]
    return _balanced(answers)


def _direct(lib, name, marker, op):
    action = lib.operations(name, marker)[op]
    try:
        action()
    except lib.ERRORS as exc:
        raw = str(exc)
        return 1, type(exc).__name__, raw, lib.redact(name, raw)
    raise ValueError("Target operation unexpectedly succeeded")


def _execute(x, *, observed):
    ops = _routes(x, 16, 40)
    results = np.empty((24, 4), dtype=bool)
    events = []
    for t, (lib, name) in enumerate(_catalog()[16:]):
        pair = x["messages"][16 + t]
        for item in range(4):
            op = int(ops[t, item])
            marker = base.tag("willowtwig" if observed else "silverfern", 4 * t + item)
            if observed:
                record = lib.run(name, marker, reverse=bool(op), strict=True)
            else:
                record = _direct(lib, name, marker, op)
            results[t, item] = base.identify(pair, record, marker)
            events.append((t, item, name, marker, *record))
    return _balanced(results), np.asarray(events, dtype=str)


def observe(x):
    """One isolated observation per scenario. Only that item is visible in its scenario."""
    reply, evidence = _execute(x, observed=True)
    return {"reply": reply, "evidence": evidence}


def targets(x):
    """Execute held operations afresh without access to observation replies."""
    truth, logs = _execute(x, observed=False)
    return {"truth": truth, "targets": logs}
