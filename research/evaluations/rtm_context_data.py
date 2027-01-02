"""R5838. Pair counterbalanced release descriptions with real retrieved diagnostics."""

from itertools import product

import numpy as np
import rtm_context_development as dev
import rtm_context_native as native
import rtm_regex_alert as io

REG = "09f53ac5be48e3000a3f4b282342b67e05497977"
NAMES = dev.NAMES + native.NAMES
NTRAIN = len(dev.NAMES)
ORDER = 583800
DEST = io.ROOT / "rtm-autoresearch-5838-context-observations.json"
TEXT = io.ROOT / "rtm-autoresearch-5838-context-text.json"


def source(name):
    return dev if name in dev.NAMES else native


def collection():
    rows = []
    for name in NAMES:
        lib = source(name)
        for tag in ("birch", "buttercup"):
            for strict in (True, False):
                record = lib.run(name, tag, False, strict)
                if record[0] != 2 - int(strict):
                    raise ValueError("Unexpected observed stage")
                rows.append((name, tag, strict, *record))
    data = np.array(rows, dtype=str).reshape(len(NAMES), 2, 2, 7)
    messages = data[:, 0, :, -1]
    np.testing.assert_array_equal(messages, data[:, 1, :, -1])
    notes = np.array([source(k).NOTES[k] for k in NAMES])
    if (
        notes.shape != (28, 2, 2)
        or len(set(messages.flat)) != 56
        or len(set(notes.flat)) != 112
        or set(dev.NAMES) & set(native.NAMES)
        or any(not s.strip() for s in messages.flat)
    ):
        raise ValueError("Overlapping or incomplete text")
    return data, messages, notes


def orders():
    rng = np.random.default_rng(ORDER)
    return rng.permutation(168), rng.permutation(224)


def isolate(value):
    return f"Text: {value}\nMeaning:"


def question(note, a, b):
    return f"Problem: {note}\nWhich error message fits?\nA. {a}\nB. {b}\nAnswer:"


def pack(messages, notes):
    enc, perm = orders()
    loc = np.argsort(enc).reshape(28, 6)
    items = np.concatenate([messages, notes.reshape(28, 4)], axis=1)
    records = np.array([isolate(s) for s in items.ravel()])[enc]
    dev_notes = np.sort(loc[:NTRAIN, 2:].ravel())
    prompts = []
    ids = []
    for i, op, style, reverse in product(
        range(len(NAMES)), range(2), range(2), range(2)
    ):
        a, b = messages[i, :: 1 - 2 * reverse]
        prompts.append(question(notes[i, op, style], a, b))
        ids.append([loc[i, 2 + 2 * op + style], loc[i, reverse], loc[i, 1 - reverse]])
    return {
        "records": records,
        "devNotes": dev_notes,
        "prompts": np.array(prompts)[perm],
        "ids": np.array(ids)[perm],
    }


def report():
    raw, messages, notes = collection()
    batch = pack(messages, notes)
    return (
        {
            "run": 5838,
            "registration": REG,
            "names": NAMES,
            "held": native.NAMES,
            "axes": "rows=tool,marker,strict then permissive,[name,marker,strict,stage,class,raw,clean]; notes=tool,operation,wording",
        },
        {"rows": raw, "messages": messages, "notes": notes},
        {
            "run": 5838,
            "registration": REG,
            "axes": "prompts=shuffled question; records=shuffled individual texts; ids=record indices [note,A,B]; devNotes=permitted rows for centering",
        },
        batch,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    a, b, c, d = report()
    io.save(DEST, a, b)
    io.save(TEXT, c, d)
