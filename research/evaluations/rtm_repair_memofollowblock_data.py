"""R8182. A third wording panel with unchanged training records and schedule."""

import numpy as np
import rtm_repair_memofollow_data as old

io, PINS, SEED, MODELS = old.io, old.PINS, old.SEED, old.MODELS
ARMS = (*old.ARMS, "oldRidge", "oldNearest", "newRidge")
REG = "f81c0c552c5b5fb4e6c209b2736e51e12dacffdf"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofollowblock-{label}.json"


DEST = file(8182, "data")


def public(d):
    return dict(**old.public(d), trainGroup=d["group"][:128].copy())


def update(d, en, ko):
    table = np.array([*en, *ko])
    if table.shape != (16, 8) or set(d["conditions"]) & set(table.ravel()):
        raise ValueError("Expected distinct test text")
    held = table[d["group"][128:], d["kind"][128:]]
    result = dict(**d)
    result["conditions"] = np.concatenate((d["conditions"][:128], held))
    public(result)
    return result


def report():
    import rtm_repair_memofollowblock_en as en
    import rtm_repair_memofollowblock_ko as ko

    d = io.load(old.DEST, PINS[8167])
    return {
        "run": 8182,
        "registration": REG,
        "sources": [PINS[8167]],
        "arms": ARMS,
        "layout": "Retain identical public receipt combinations and training material. Substitute fresh evaluation language. Family IDs are available on training examples only.",
    }, update(d, en.TEST, ko.TEST)


if __name__ == "__main__":
    io.save(DEST, *report())
