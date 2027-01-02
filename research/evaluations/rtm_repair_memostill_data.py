"""R8350. Two fresh bilingual panels of ambiguous tool histories."""

import numpy as np
import rtm_repair_memotwin_data as p
from rtm_repair_memopair_support import table

io, PINS, MODELS = p.io, p.PINS, p.MODELS
REG = "79ee1f7c46efad2ae9ef7dc641eb59e4956e10b0"
SEED = 835001
states = p.states


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memostill-{label}.json"


DEST = file(8350, "data")


def panel():
    import rtm_repair_memostill_form as ordinary
    import rtm_repair_memostill_shift as shift

    return np.array((*ordinary.EN, *shift.EN, *ordinary.KO, *shift.KO))


def order():
    return np.random.default_rng(SEED).permutation(256)


def simulate(group, kind):
    rng = np.random.default_rng(SEED)
    rng.permutation(256)
    types = np.concatenate([rng.permutation(8) for _ in range(2)])
    changed = np.concatenate([rng.permutation(8) for _ in range(2)])
    templates = table()[types].copy()
    templates[np.arange(16), changed] ^= 1
    first = templates[group % 16]
    near = (first != table()[kind ^ 1]).sum(1) < 4
    public = np.where(near[:, None], first, 1 - first)
    seq = np.array([rng.permutation(8) for _ in range(16)])
    a, c = rng.integers(2, size=(2, 16, 8))
    bits = np.stack([a, a ^ ((seq >> 1) & 1), c, c ^ (seq & 1), seq >> 2], -1)
    return public, bits[group % 16]


def report():
    from rtm_repair_memotwin_bound import audit

    source = io.load(p.DEST, PINS[8332])
    words = panel()

    def norm(s):
        return "".join(x for x in s.casefold() if x.isalnum())

    held = {norm(s) for s in words.flat}
    if (
        words.shape != (32, 8)
        or len(held) != 256
        or held.intersection(map(norm, source["conditions"]))
    ):
        raise ValueError("Duplicate or malformed condition")
    group, kind = divmod(order(), 8)
    y, bits = simulate(group, kind)
    allowed = audit(y)["support"]
    eq = np.testing.assert_array_equal
    eq(np.sort(states(bits)), np.tile(np.arange(8), (256, 1)))
    for j in range(32):
        ix = group == j
        eq(np.unique(bits[ix], axis=0).shape[0], 1)
        vals, counts = np.unique(y[ix], axis=0, return_counts=True)
        eq(counts, [4, 4])
        eq(vals[0] + vals[1], 1)
        for val in vals:
            same = ix & (y == val).all(-1)
            eq(np.sort(kind[same] ^ 1), np.flatnonzero(allowed[same][0]))
    return {
        "run": 8350,
        "registration": REG,
        "sources": [PINS[8332]],
        "seed": SEED,
        "layout": "128 archived training requests and 256 fresh instructions. No evaluation targets or group labels. Fixed public histories.",
    }, {
        "bits": np.concatenate((source["bits"][:128], bits)),
        "conditions": np.r_[source["conditions"][:128], words[group, kind]],
        "language": np.r_[source["language"][:128], group // 16],
        "general": source["general"],
        "train": source["train"],
        "episode": y,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
