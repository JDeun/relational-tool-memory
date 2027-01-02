"""R8332. Four equally common causes of each observed episode, with fresh requests."""

import numpy as np
import rtm_repair_memopair_data as p
from rtm_repair_memopair_support import table

io, PINS, MODELS = p.io, p.PINS, p.MODELS
REG = "76e409be0b7170500b3d7f3e2bf531f6c3a23de5"
SEED = 833201


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotwin-{label}.json"


DEST = file(8332, "data")


def order():
    return 128 + np.random.default_rng(SEED).permutation(128)


def panel():
    import rtm_repair_memotwin_forms as f
    import rtm_repair_memotwin_talk as t

    return np.array((*f.EN, *t.EN, *f.KO, *t.KO))


def states(bits):
    a, b, c, d, q = np.moveaxis(bits, -1, 0)
    return 4 * q + 2 * (a ^ b) + (c ^ d)


def simulate(group, kind):
    rng = np.random.default_rng(SEED)
    rng.permutation(128)
    rule = rng.permutation(8)
    swap = rng.permutation(8)
    y = table()[rule].copy()
    y[np.arange(8), swap] ^= 1
    # Complementary observations partition the eight latent rules.
    first = y[group % 8]
    distance = (first != table()[kind ^ 1]).sum(-1)
    public = np.where((distance < 4)[:, None], first, 1 - first)
    sequence = np.stack([rng.permutation(8) for _ in range(8)])
    a, c = rng.integers(2, size=(2, 8, 8))
    b = a ^ ((sequence >> 1) & 1)
    d = c ^ (sequence & 1)
    bits = np.stack([a, b, c, d, sequence >> 2], -1)
    return public, bits[group % 8]


def report():
    import rtm_repair_memoagreecheck_data as panel4
    import rtm_repair_memodispute_data as panel3
    import rtm_repair_memosplit_data as panel5
    from rtm_repair_memotwin_bound import audit

    pins = [8167, 8182, 8191, 8203, 8215, 8230, 8254, 8272]
    source, *prior = [
        io.load(m.DEST, PINS[n])
        for n, m in zip(
            pins,
            (
                p.old.old,
                p.old,
                panel3,
                panel4,
                panel5,
                p.last.previous.previous,
                p.last,
                p,
            ),
            strict=True,
        )
    ]

    def norm(s):
        return "".join(k for k in s.casefold() if k.isalnum())

    words = panel()
    seen = {norm(s) for v in [source, *prior] for s in v["conditions"]}
    new = {norm(s) for s in words.flat}
    if words.shape != (16, 8) or len(new) != 128 or seen & new:
        raise ValueError(f"Repeated or malformed clauses {seen & new}")
    index = order()
    group, kind = source["group"][index], source["kind"][index]
    y, bits = simulate(group, kind)
    seq = states(bits)
    eq = np.testing.assert_array_equal
    eq(np.sort(seq, axis=1), np.broadcast_to(np.arange(8), seq.shape))
    support = audit(y)["support"]
    for g in range(16):
        rows = group == g
        eq(np.sort(kind[rows]), np.arange(8))
        eq(np.unique(bits[rows], axis=0).shape[0], 1)
        values, count = np.unique(y[rows], axis=0, return_counts=True)
        eq(count, [4, 4])
        eq(values.sum(0), 1)
        for obs in values:
            same = rows & (y == obs).all(-1)
            eq(np.sort(kind[same] ^ 1), np.flatnonzero(support[same][0]))
    base = prior[-1]
    return {
        "run": 8332,
        "registration": REG,
        "sources": [PINS[n] for n in pins],
        "seed": SEED,
        "layout": "128 archived training conditions then 128 new bilingual requests. No test targets, rule indices or distances. One noisy observation per request.",
    }, {
        "bits": np.concatenate([base["bits"][:128], bits]),
        "language": np.r_[base["language"][:128], group // 8],
        "conditions": np.concatenate([base["conditions"][:128], words[group, kind]]),
        "general": base["general"],
        "train": base["train"],
        "episode": y,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
