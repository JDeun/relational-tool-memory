"""R8272. Matched language pairs, randomized states and a separate historical bank."""

import numpy as np
import rtm_repair_memodiscount_data as last

io, PINS, MODELS, old = last.io, last.PINS, last.MODELS, last.old
SEED = 827201
REG = "bee71c4c2d9904ee8b43fa75d2cc77abe27570c7"
ARMS = (
    "slot",
    "plain",
    "drop",
    "noQuery",
    "external",
    "strict",
    "noHistory",
    "skip",
    "off",
    "past",
    "restore",
    "clean",
    "flipped",
    "cleanSkip",
    "flippedSkip",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopair-{label}.json"


DEST = file(8272, "data")


def pairs(original):
    rows = 128 + np.random.default_rng(SEED).permutation(128)
    pair = original["group"][rows] % 8 * 8 + original["kind"][rows]
    np.testing.assert_array_equal(np.sort(pair), np.repeat(np.arange(64), 2))
    return rows, pair


def simulation(pair):
    rng = np.random.default_rng(SEED + 1)
    state = np.stack([rng.permutation(8) for _ in range(64)])
    a, c = rng.integers(2, size=(2, 64, 8))
    bits = np.stack((a, a ^ ((state >> 1) & 1), c, c ^ (state & 1), state >> 2), axis=2)
    bank = np.random.default_rng(SEED + 2).choice(128, 80, replace=False)
    rng = np.random.default_rng(SEED + 3)
    damage = np.stack([rng.choice(8, 2, replace=False) for _ in range(64)])
    return bits[pair], bank, damage[pair]


def panel():
    import rtm_repair_memopair_forms as f
    import rtm_repair_memopair_talk as t

    return np.array((*f.EN, *t.EN, *f.KO, *t.KO))


def report():
    import rtm_repair_memoagreecheck_data as panel4
    import rtm_repair_memodispute_data as panel3
    import rtm_repair_memosplit_data as panel5

    pins = [8167, 8182, 8191, 8203, 8215, 8230, 8254]
    original, *prior = [
        io.load(m.DEST, PINS[n])
        for n, m in zip(
            pins,
            (old.old, old, panel3, panel4, panel5, last.previous.previous, last),
            strict=True,
        )
    ]
    words = panel()

    def normalize(s):
        return "".join(c for c in s.casefold() if c.isalnum())

    seen = {normalize(s) for a in [original, *prior] for s in a["conditions"]}
    new = {normalize(s) for s in words.flat}
    if words.shape != (16, 8) or len(new) != 128 or seen & new:
        raise ValueError(f"Duplicate or malformed panel {seen & new}")
    rows, pair = pairs(original)
    bits, bank, damage = simulation(pair)
    v = last.public(prior[-1])
    v["bits"][128:] = bits
    v["conditions"] = np.r_[
        v["conditions"][:128], words[original["group"][rows], original["kind"][rows]]
    ]
    v["language"][128:] = original["language"][rows]
    public = last.public(v)
    public["archive"] = prior[-1]["conditions"][128:][bank]
    public["damage"] = damage
    a, b, c, d, q = prior[-1]["bits"][128:][bank].transpose(2, 0, 1)
    order = (4 * q + 2 * (a ^ b) + (c ^ d)).argsort(1)
    past = io.load(last.file(8258, "score"), PINS[8258])["target"][bank]
    public["archiveTruth"] = np.take_along_axis(past, order, axis=1)
    return {
        "run": 8272,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[n] for n in pins + [8258]],
        "layout": "64 meaning pairs. Historical bank and damage available to the simulation only. No held-out targets, grouping or rules.",
    }, public


if __name__ == "__main__":
    io.save(DEST, *report())
