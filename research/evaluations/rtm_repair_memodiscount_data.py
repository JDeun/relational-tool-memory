"""R8254. New expressions, fresh service transitions, unchanged stored training evidence."""

import numpy as np
import rtm_repair_memoplaceone_data as previous

old = previous.previous.old
public, io, PINS, MODELS = previous.public, previous.io, previous.PINS, previous.MODELS
SEED = 825401
REG = "2a5cf414f36cbf93c052c3ab02bce6ad1cc024c4"
ARMS = (
    "slot",
    "prior",
    "external",
    "noReceipts",
    "noQuery",
    "restore",
    "noHistory",
    "noCheck",
    "off",
    "stale",
    "staleZero",
    "staleSkip",
    "strict",
    "staleStrict",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodiscount-{label}.json"


DEST = file(8254, "data")


def states():
    """Randomize row order and draw independent old approval flags for each row."""
    rng = np.random.default_rng(SEED + 1)
    state = np.stack([rng.permutation(8) for _ in range(128)])
    a, c = rng.integers(2, size=(2, 128, 8))
    return np.stack((a, a ^ ((state >> 1) & 1), c, c ^ (state & 1), state >> 2), axis=2)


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
    v["language"][128:] = original["language"][rows]
    v["bits"][128:] = states()
    conditions = fresh[original["group"][rows], original["kind"][rows]]
    v["conditions"] = np.concatenate([v["conditions"][:128], conditions])
    return public(v)


def report():
    import rtm_repair_memoagreecheck_data as panel4
    import rtm_repair_memodiscount_en as en
    import rtm_repair_memodiscount_ko as ko
    import rtm_repair_memodispute_data as panel3
    import rtm_repair_memosplit_data as panel5

    pins = [8167, 8182, 8191, 8203, 8215, 8230]
    original, *prior = [
        io.load(src.DEST, PINS[n])
        for n, src in zip(
            pins, (old.old, old, panel3, panel4, panel5, previous.previous), strict=True
        )
    ]
    return {
        "run": 8254,
        "registration": REG,
        "seed": SEED,
        "stateSeed": SEED + 1,
        "sources": [PINS[i] for i in pins],
        "layout": "128 new wordings, 1024 refreshed transitions. Held-out rule, reply and family absent.",
    }, update(original, prior, en.TEST, ko.TEST)


if __name__ == "__main__":
    io.save(DEST, *report())
