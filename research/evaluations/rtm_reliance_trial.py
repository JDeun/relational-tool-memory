"""Run one purchased check per scenario, then execute separate target operations."""

import numpy as np
import rtm_exemplar_trial as prior
import rtm_reliance_data as data

base = prior.base
COLUMNS = prior.COLUMNS


def _routes(x, catalog):
    notes, messages = np.asarray(x["notes"]), np.asarray(x["messages"])
    if notes.shape != (24, 4) or messages.shape != (24, 2):
        raise ValueError("Expected four descriptions and two diagnostics per tool")
    if len(catalog) != 24 or len({name for _, name in catalog}) != 24:
        raise ValueError("Expected 24 unique tool names")
    for texts in (notes, messages):
        if (
            any(not isinstance(s, str) or not s.strip() for s in texts.flat)
            or len({s.strip().rstrip(".").casefold() for s in texts.flat}) != texts.size
        ):
            raise ValueError("Empty or repeated release text")
    routes = np.empty(notes.shape, dtype=np.uint8)
    for t, (lib, name) in enumerate(catalog):
        if name not in lib.NAMES or name not in lib.NOTES:
            raise ValueError("Unregistered tool")
        groups = lib.NOTES[name]
        if tuple(map(len, groups)) != (2, 2):
            raise ValueError("Expected two paraphrases per operation")
        by_note = {s: j for j, group in enumerate(groups) for s in group}
        if set(notes[t]) != set(by_note):
            raise ValueError("Description does not belong to this tool")
        routes[t] = [by_note[s] for s in notes[t]]
    return routes


def validate(x):
    """Resolve descriptions to operation indices independently of message slots."""
    return _routes(x, data.catalog())


def _execute(x, *, observed):
    catalog = data.catalog()
    routes = _routes(x, catalog)
    labels = np.empty(routes.shape, dtype=bool)
    logs = []
    for t, (lib, name) in enumerate(catalog):
        pair = x["messages"][t]
        for item, op in enumerate(routes[t]):
            marker = base.tag(
                "rowanleaf" if observed else "juniperbranch", 4 * t + item
            )
            if observed:
                record = lib.run(name, marker, reverse=bool(op), strict=True)
            else:
                record = prior._direct(lib, name, marker, int(op))
            labels[t, item] = base.identify(pair, record, marker)
            logs.append((t, item, name, marker, *record))
        if any(len(set(labels[t, routes[t] == j])) != 1 for j in (0, 1)):
            raise ValueError("Inconsistent replies for equivalent requests")
    return prior._balanced(labels), np.asarray(logs, dtype=str)


def observe(x):
    """Each cell is visible only to a policy purchasing that particular check."""
    reply, evidence = _execute(x, observed=True)
    return {"reply": reply, "evidence": evidence}


def targets(x):
    """Direct operation calls independent of purchase outcomes and prices."""
    truth, logs = _execute(x, observed=False)
    return {"truth": truth, "targets": logs}
