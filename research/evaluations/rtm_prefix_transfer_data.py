"""R5868. Freeze historical diagnostics and reuse the R5853 text-only encoder inputs."""

import numpy as np
import rtm_identifier_data as prior
import rtm_prefix_native as native

io = prior.io
old = prior.old
REG = "18bcfbf2f83d521969a85e5de52b466700c734bf"
ORIGINAL = prior.ORIGINAL
BEFORE = prior.BEFORE
IDENTIFIER = "703c33b83d721148f897d83ad9a2e0ceb45fb911983ed095effd4b86574e778d"
SEED = prior.SEED
orders = prior.orders
query = prior.query
table = prior.table
pack = prior.pack


def file(n, s):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-{s}.json"


DEST = file(5868, "observations")
TEXT = file(5868, "text")


def _history():
    names = old.NAMES + prior.prior.novel.NAMES + prior.native.NAMES + native.NAMES
    if len(native.NAMES) != 12 or len(names) != 64 or len(set(names)) != 64:
        raise ValueError("Duplicate or missing tool")
    original = io.load(old.DEST, ORIGINAL)
    second = io.load(prior.prior.DEST, BEFORE)
    third = io.load(prior.DEST, IDENTIFIER)
    for key, shape in (("messages", (28, 2)), ("notes", (28, 2, 2))):
        for source in (original, second, third):
            if source[key].shape != shape or not np.array_equal(
                source[key][:16], original[key][:16]
            ):
                raise ValueError("Unexpected development histories")
    return original, second, third


def report():
    original, second, third = _history()
    rows = []
    for name in native.NAMES:
        for marker in native.MARKERS:
            for strict in (True, False):
                record = native.run(name, marker, reverse=False, strict=strict)
                stage, klass, raw, clean = record
                if (
                    stage != 2 - int(strict)
                    or not klass
                    or not raw
                    or not clean.strip()
                    or marker in clean
                    or native.redact(name, raw) != clean
                ):
                    raise ValueError("Invalid historical event")
                rows.append((name, marker, strict, *record))
    logs = np.array(rows, str).reshape(12, 2, 2, 7)
    msg = logs[:, 0, :, -1]
    if not np.array_equal(msg, logs[:, 1, :, -1]):
        raise ValueError("Marker-dependent diagnostic")
    desc = np.array([native.NOTES[name] for name in native.NAMES])
    if desc.shape != (12, 2, 2) or any(
        not text.strip() or text.endswith(".") for text in desc.flat
    ):
        raise ValueError("Unexpected descriptions")
    for key, new, count in (("messages", msg, 128), ("notes", desc, 256)):
        groups = (original[key], second[key][16:], third[key][16:], new)
        texts = {
            (s.rstrip(".") if key == "notes" else s).casefold()
            for group in groups
            for s in group.flat
        }
        if len(texts) != count:
            raise ValueError("Repeated phrase")
    messages = np.concatenate((original["messages"][:16], msg))
    notes = np.concatenate((original["notes"][:16], desc))
    meta = {"registration": REG, "run": 5868}
    return (
        {
            **meta,
            "held": native.NAMES,
            "prior": [ORIGINAL, BEFORE, IDENTIFIER],
            "axes": "rows = new tools,marker,setting,[name,marker,strict,stage,class,raw,clean]. messages and notes include original development set first.",
        },
        {"messages": messages, "notes": notes, "rows": logs},
        meta,
        pack(messages, notes),
    )


if __name__ == "__main__":
    if not __debug__ or len(REG) != 40:
        raise RuntimeError("Set the registration commit and enable assertions")
    a, b, c, d = report()
    io.save(DEST, a, b)
    io.save(TEXT, c, d)
