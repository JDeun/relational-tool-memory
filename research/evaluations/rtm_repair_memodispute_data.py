"""R8191. Blind prediction inputs for one intervention per new request."""

import numpy as np
import rtm_repair_memofollowblock_data as old

REG = "1abc623b0efe8f54ca5415bea52bef27f8a6ff1c"
SEED = 819101
io, PINS, MODELS = old.io, old.PINS, old.MODELS
ARMS = (
    "slot",
    "amount",
    "external",
    "noJoint",
    "noIndividuals",
    "restore",
    "prior",
    "nearest",
    "off",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodispute-{label}.json"


DEST = file(8191, "data")


def update(original, prior, en, ko):
    # Public tensor only. Never save a held-out answer or family ID in the GPU input.
    test = np.asarray((*en, *ko))
    previous = set(original["conditions"]) | set(prior["conditions"])
    if (
        test.shape != (16, 8)
        or len(set(test.flat)) != 128
        or previous.intersection(test.flat)
    ):
        raise ValueError("Expected unseen wording")
    v = old.old.public(original)
    order = np.random.default_rng(SEED).permutation(128)
    for key in ("language", "bits"):
        x = v[key]
        x[128:] = x[128:][order]
    g = original["group"][128:][order]
    k = original["kind"][128:][order]
    v["conditions"] = np.concatenate((v["conditions"][:128], test[g, k]))
    return old.old.public(v)


def report():
    import rtm_repair_memodispute_en as en
    import rtm_repair_memodispute_ko as ko

    a = io.load(old.old.DEST, PINS[8167])
    b = io.load(old.DEST, PINS[8182])
    return {
        "run": 8191,
        "registration": REG,
        "sources": [PINS[8167], PINS[8182]],
        "seed": SEED,
        "layout": "Held-out wording and records, training responses only. New request order. No test rule IDs or outcomes.",
    }, update(a, b, en.TEST, ko.TEST)


if __name__ == "__main__":
    io.save(DEST, *report())
