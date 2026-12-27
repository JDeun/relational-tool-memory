"""Preserve actual actions and historical utterances after repairing a stale report."""

import json

import rtm_repair_memodaydory_moorhawk as m


def flip(path):
    if not path:
        return path
    (a, b), *tail = path
    return ((a, 1 - b), *tail)


def state(path):
    p = m.posterior(1, path)
    return p, m.pick(p), m.plan(p, 6 - len(path))[1]


def visit(mode, book, path=(), spoken=()):
    bad = flip(path)
    phases = [
        state(s) for s in (bad, flip(bad), flip(flip(bad)), flip(flip(flip(bad))))
    ]
    assert phases[:2] == phases[2:] and flip(bad) == path
    good = phases[1]
    seen = phases[0] if mode == "never" or (mode == "late" and len(path) == 1) else good
    answer, a = seen[1:]
    book["nodes"] += 1
    if path:
        book["changes"] += int(phases[0][1] != good[1])
        book["actions"] += int(phases[0][2] != good[2])
    record = spoken + (answer,)
    if a == m.STOP:
        final = answer if mode == "never" else good[1]
        book["leaves"].append(
            {"observed": path, "utterances": record, "current": final}
        )
        return m.report(good[0], path, final)
    return m.plus([visit(mode, book, path + ((a, b),), record) for b in m.B])


def study():
    result = {}
    for mode in ("now", "late", "never"):
        book = {"nodes": 0, "actions": 0, "changes": 0, "leaves": []}
        book["metrics"] = visit(mode, book)
        assert book["metrics"][-1] == 1
        result[mode] = book
    assert result["now"]["metrics"] == m.apply(1, 6, 1)
    return result


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
