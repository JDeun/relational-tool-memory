"""R8215. Blind prediction inputs for one intervention per new request."""

import numpy as np
import rtm_repair_memofollowblock_data as old

REG = "f256cc4407eb2e799a8540345223a4f385f24197"
SEED = 821501
io, PINS, MODELS = old.io, old.PINS, old.MODELS
ARMS = (
    "slot",
    "noHistoryFit",
    "external",
    "noReceipts",
    "noQuery",
    "restore",
    "noHistory",
    "noCheck",
    "off",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memosplit-{label}.json"


DEST = file(8215, "data")


def public(v):
    group = v["trainGroup"]
    if group.dtype.kind not in "iu" or not np.array_equal(
        np.sort(group), np.repeat(np.arange(16), 8)
    ):
        raise ValueError("Training group mismatch")
    return dict(**old.old.public(v), trainGroup=group.copy())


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
    v = old.public(original)
    order = np.random.default_rng(SEED).permutation(128)
    for key in ("language", "bits"):
        x = v[key]
        x[128:] = x[128:][order]
    g = original["group"][128:][order]
    k = original["kind"][128:][order]
    v["conditions"] = np.concatenate((v["conditions"][:128], test[g, k]))
    return public(v)


def report():
    import rtm_repair_memoagreecheck_data as last_panel
    import rtm_repair_memodispute_data as old_panel
    import rtm_repair_memosplit_en as en
    import rtm_repair_memosplit_ko as ko

    last = io.load(last_panel.DEST, PINS[8203])
    earlier = io.load(old_panel.DEST, PINS[8191])
    a = io.load(old.old.DEST, PINS[8167])
    b = io.load(old.DEST, PINS[8182])
    if (set(last["conditions"]) | set(earlier["conditions"])) & set(
        np.asarray((*en.TEST, *ko.TEST)).flat
    ):
        raise ValueError("Duplicate wording")
    return {
        "run": 8215,
        "registration": REG,
        "sources": [PINS[8167], PINS[8182], PINS[8191], PINS[8203]],
        "seed": SEED,
        "layout": "Held-out wording and records, training responses only. New request order. No test rule IDs or outcomes.",
    }, update(a, b, en.TEST, ko.TEST)


if __name__ == "__main__":
    io.save(DEST, *report())
