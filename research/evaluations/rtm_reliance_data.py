"""R5941. Disjoint tools and shuffled, unlabelled input to the two readers."""

import numpy as np
import rtm_concordance_data as old
import rtm_reliance_first as first
import rtm_reliance_second as second

REG = "da0d470a8e90d6a481fc38d9a428f3b6548bf0ba"
SEED = 594101
io = old.io
file = old.prior.file
DEST = file(5941, "observations")
TEXT = file(5941, "reliance-text")
SOURCES = (first, second)


def catalog():
    return [(lib, k) for lib in SOURCES for k in lib.NAMES]


def previous():
    prior = old.prior
    names = (
        prior.old.NAMES
        + prior.prior.prior.novel.NAMES
        + prior.prior.native.NAMES
        + prior.native.NAMES
        + old.base.data.native.NAMES
        + old.native.NAMES
    )
    groups = (
        *prior._history(),
        io.load(prior.DEST, old.base.data.BEFORE),
        io.load(old.base.data.DEST, old.base.OBS),
        io.load(old.DEST, OBS),
    )
    return names, groups


OBS = "4d8a5cad447b55199baab69d6227e44ec006d6d4e76eb35d540cdfc105ca0d7f"


def order():
    rng = np.random.default_rng(SEED)
    notes, errors = map(
        np.stack,
        zip(
            *[(rng.permutation(4), rng.permutation(2)) for _ in range(24)], strict=True
        ),
    )
    return notes, errors, rng.permutation(192), rng.permutation(144)


def pack(notes, messages):
    if notes.shape != (24, 4) or messages.shape != (24, 2):
        raise ValueError("Invalid release")
    fmt = old.prior.old
    prompts = np.array(
        [
            fmt.question(s, *pair[::step])
            for group, pair in zip(notes, messages, strict=True)
            for s in group
            for step in (1, -1)
        ]
    )
    records = np.array(
        [fmt.isolate(s) for s in np.concatenate((messages, notes), axis=1).ravel()]
    )
    _, _, p, r = order()
    if len(set(prompts)) != 192 or len(set(records)) != 144:
        raise ValueError("Repeated display")
    return {"prompts": prompts[p], "records": records[r]}


def report():
    previous_names, prior = previous()
    names = tuple(name for _, name in catalog())
    if len(names) != 24 or len(set(previous_names + names)) != 112:
        raise ValueError("Overlapping tools")
    logs = []
    for lib, name in catalog():
        for marker in ("hazel", "hawthorn"):
            for strict in (True, False):
                record = lib.run(name, marker, False, strict)
                if (
                    record[0] != 2 - int(strict)
                    or marker in record[-1]
                    or not record[-1].strip()
                    or lib.redact(name, record[-2]) != record[-1]
                ):
                    raise ValueError("Changed historical operation: " + name)
                logs.append((name, marker, strict, *record))
    rows = np.array(logs, str).reshape(24, 2, 2, 7)
    np.testing.assert_array_equal(rows[:, 0, :, -1], rows[:, 1, :, -1])
    messages = rows[:, 0, :, -1]
    notes = np.array([lib.NOTES[name] for lib, name in catalog()]).reshape(24, 4)
    for k, new, n in (("notes", notes, 448), ("messages", messages, 224)):
        groups = [prior[0][k], *(group[k][16:] for group in prior[1:]), new]
        normalized = [
            s.strip().rstrip(".").casefold() for g in groups for s in g.ravel()
        ]
        if len(set(normalized)) != n:
            from collections import Counter

            raise ValueError(
                "Repeated "
                + k
                + str([s for s, c in Counter(normalized).items() if c > 1])
            )
    pick, swap, _, _ = order()
    tools = np.arange(24)[:, None]
    notes = notes[tools, pick]
    messages = messages[tools, swap]
    meta = {"run": 5941, "registration": REG, "seed": SEED}
    return (
        {
            **meta,
            "names": names,
            "axes": "rows=tool,marker,operation,events; notes and messages independently shuffled per tool.",
        },
        {"rows": rows, "notes": notes, "messages": messages},
        meta,
        pack(notes, messages),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    m, r, doc, x = report()
    io.save(DEST, m, r)
    io.save(TEXT, doc, x)
