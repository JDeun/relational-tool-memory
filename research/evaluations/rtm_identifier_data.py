"""R5853. Collect past settings. Keep current operation, tool and bit labels out of encoder inputs."""

import numpy as np
import rtm_context_novel_data as prior
import rtm_identifier_native as native

old = prior.data
io = prior.io
REG = "2b84270aa16bba1405aa15d17e4e98439acb2fe0"
BEFORE = "64e2c4362a25a13f3b562c59a4ab6bddabf3d16eb4b58707eca4e58e7cf00433"
ORIGINAL = prior.gate.source.trial.OLD
SEED = 585300


def file(n, s):
    return io.ROOT / f"rtm-autoresearch-{n}-identifier-{s}.json"


DEST = file(5853, "observations")
TEXT = file(5853, "text")


def orders():
    rng = np.random.default_rng(SEED)
    return rng.permutation(112), rng.integers(0, 2, size=112), rng.permutation(224)


def query(s):
    return f"Problem: {s}\nWhich error code, A or B?\nAnswer:"


def table(s, a, b):
    return f"Stored codes:\nA = {a}\nB = {b}\n" + query(s)


def pack(messages, notes):
    x = old.pack(messages, notes)
    one, flip, two = orders()
    repeated = np.repeat(messages, 4, axis=0)
    note = notes.ravel()
    display = np.array(
        [
            table(s, a, b)
            for s, (u, v) in zip(note, repeated, strict=True)
            for a, b in ((u, v), (v, u))
        ]
    )
    canonical = x["ids"][np.argsort(old.orders()[1])]
    ids = canonical[2 * np.arange(112) + flip][one]
    prompts = np.array([query(s) for s in note])[one]
    if len(set(prompts)) != 112 or len(set(display)) != 224:
        raise ValueError("Unexpected duplicate")
    return {
        "records": x["records"],
        "devNotes": x["devNotes"],
        "prompts": prompts,
        "ids": ids,
        "direct": x["prompts"],
        "table": display[two],
    }


def report():
    original = io.load(old.DEST, ORIGINAL)
    second = io.load(prior.DEST, BEFORE)
    if len(native.NAMES) != 12 or set(native.NAMES) & (
        set(old.NAMES) | set(prior.novel.NAMES)
    ):
        raise ValueError("Duplicate tool")
    rows = []
    for key in native.NAMES:
        for marker in native.MARKERS:
            for strict in (True, False):
                rec = native.run(key, marker, False, strict)
                if rec[0] != 2 - int(strict) or not rec[-1] or marker in rec[-1]:
                    raise ValueError("Invalid historical event")
                rows.append((key, marker, strict, *rec))
    logs = np.array(rows, str).reshape(12, 2, 2, 7)
    msg = logs[:, 0, :, -1]
    np.testing.assert_array_equal(logs[:, 1, :, -1], msg)
    desc = np.array([native.NOTES[k] for k in native.NAMES])
    for key, x, n in (("messages", msg, 104), ("notes", desc, 208)):
        if len(set(original[key].flat) | set(second[key].flat) | set(x.flat)) != n:
            raise ValueError("Repeated phrase")
    messages = np.concatenate((original["messages"][:16], msg))
    notes = np.concatenate((original["notes"][:16], desc))
    batch = pack(messages, notes)
    meta = {"registration": REG, "run": 5853}
    return (
        {
            **meta,
            "held": native.NAMES,
            "prior": [ORIGINAL, BEFORE],
            "axes": "rows = new tools,marker,setting,[name,marker,strict,stage,class,raw,clean]. messages and notes include original development set first.",
        },
        {"messages": messages, "notes": notes, "rows": logs},
        meta,
        batch,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    a, b, c, d = report()
    io.save(DEST, a, b)
    io.save(TEXT, c, d)
