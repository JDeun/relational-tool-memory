"""R7411. Executable call pairs for a domain transfer test with frozen calibration."""

import numpy as np
import rtm_repair_keycopy_data as earlier

io, PINS, MODELS, prior = earlier.io, earlier.PINS, earlier.MODELS, earlier.prior
REG = "b68ce62c1624cc6d12d4919e3139b9a8ef4145bc"
SEED = 741101


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-apibind-{label}.json"


DEST = file(7411, "data")


def question(lang, a, b):
    if lang:
        return f"\n선택한 Python 호출식을 실행하면 어떤 값이 나오나요?\nA. {a}\nB. {b}\n답 (A 또는 B):"
    return f"\nWhat value does the selected Python call return?\nA. {a}\nB. {b}\nAnswer (A or B):"


def panel(entries, index, old):
    if len(entries) != 32 or len({s for row in entries for s in row[:2]}) != 64:
        raise ValueError("Expected 64 distinct calls")
    if any(
        len(row) != 4
        or row[2] == row[3]
        or any(not s or not s.isprintable() for s in row)
        for row in entries
    ):
        raise ValueError("Ambiguous call outputs")
    if index.shape != (128, 2) or not np.array_equal(
        np.sort(index[:, 1]), np.repeat([0, 1], 64)
    ):
        raise ValueError("Unbalanced ticket languages")
    rng = np.random.default_rng(SEED)
    tickets = np.stack(
        [
            rng.permutation(np.flatnonzero(index[:, 1] == lang)).reshape(32, 2)
            for lang in (0, 1)
        ],
        axis=1,
    )
    objects = old["objects"][:64].tolist()
    suffix = old["suffix"][:64].tolist()
    route = old["route"][:64].tolist()
    for i, lang, call, answer in np.ndindex(32, 2, 2, 2):
        pair = entries[i]
        objects.append(pair[:2][::-1] if call else pair[:2])
        values = pair[2:][::-1] if answer else pair[2:]
        suffix.append(question(lang, *values))
        route.append([8 + i, lang, call, answer, tickets[i, lang, call]])
    route = np.asarray(route, dtype=np.int64)
    return {
        "objects": np.asarray(objects, dtype=str),
        "suffix": np.asarray(suffix, dtype=str),
        "route": route,
        "language": route[:, 1].copy(),
        "calls": np.asarray(entries, dtype=str),
        "general": old["general"],
        "key": old["key"],
    }


def report():
    from rtm_repair_apibind_numeric import entries as numeric
    from rtm_repair_apibind_text import entries as text

    old = io.load(earlier.DEST, PINS[7399])
    index = io.load(prior.DEST, PINS[7369])["index"][:, :2]
    return {
        "run": 7411,
        "registration": REG,
        "sources": [PINS[7369], PINS[7399]],
        "layout": "Original eight calibration pairs, then 16 numeric or collection and 16 text pairs. Recorded calls and reprs, bilingual displays crossed with both orders. Language-only ticket shuffle, seed 741101.",
    }, panel(numeric() + text(), index, old)


if __name__ == "__main__":
    io.save(DEST, *report())
