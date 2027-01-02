"""R8230. New wording with unchanged public training inputs and diagnostic schedule."""

import numpy as np
import rtm_repair_memosplit_data as previous

old = previous.old
public, io, PINS, MODELS = previous.public, previous.io, previous.PINS, previous.MODELS
SEED = 823001
REG = "00770b5cdfb3a96025917f00aaf4b6a347ac0240"
ARMS = ("slot", "prior", *previous.ARMS[2:])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memomentor-{label}.json"


DEST = file(8230, "data")


def update(original, prior, en, ko):
    fresh = np.asarray((*en, *ko))
    if (
        fresh.shape != (16, 8)
        or len(set(fresh.flat)) != 128
        or any(
            set(v["conditions"]).intersection(fresh.flat) for v in (original, *prior)
        )
    ):
        raise ValueError("Repeated or malformed wording")
    v = old.public(original)
    rows = 128 + np.random.default_rng(SEED).permutation(128)
    for key in ("language", "bits"):
        v[key][128:] = original[key][rows]
    conditions = fresh[original["group"][rows], original["kind"][rows]]
    v["conditions"] = np.concatenate([v["conditions"][:128], conditions])
    return public(v)


def report():
    import rtm_repair_memoagreecheck_data as panel4
    import rtm_repair_memodispute_data as panel3
    import rtm_repair_memomentor_en as en
    import rtm_repair_memomentor_ko as ko

    pins = [8167, 8182, 8191, 8203, 8215]
    original, *prior = [
        io.load(src.DEST, PINS[n])
        for n, src in zip(pins, (old.old, old, panel3, panel4, previous), strict=True)
    ]
    return {
        "run": 8230,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[i] for i in pins],
        "layout": "Training receipts and responses, new test expressions with no test rule labels, outcomes or family ids.",
    }, update(original, prior, en.TEST, ko.TEST)


if __name__ == "__main__":
    io.save(DEST, *report())
