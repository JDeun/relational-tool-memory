"""R8167. Cross eight rush predicates with eight independent tool states."""

from functools import cache

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "1a79acb9fc812099de13842de9589a9b8d5aea02"
MODELS = ("qwen", "gemma")
SEED = 816701
ARMS = (
    "slot",
    "amount",
    "external",
    "off",
    "noJoint",
    "noIndividuals",
    "corrupt",
    "restore",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofollow-{label}.json"


DEST = file(8167, "data")


def public(d):
    if (
        d["bits"].shape != (256, 8, 5)
        or d["train"].shape != (128, 8)
        or d["conditions"].shape != (256,)
        or d["steps"].shape != (128, 16)
    ):
        raise ValueError("Incomplete follow-up trials")
    if not np.isin(d["bits"], (0, 1)).all() or len(set(d["conditions"])) != 256:
        raise ValueError("Invalid receipts or duplicate conditions")
    for epoch in d["steps"].reshape(2, -1):
        np.testing.assert_array_equal(np.sort(epoch), np.arange(1024))
    return {
        k: d[k].copy()
        for k in ("bits", "conditions", "language", "steps", "train", "general")
    }


def answers(bits, kind):
    a, b, c, d, q = bits.transpose(2, 0, 1)
    tests = np.stack(
        (
            q,
            1 - q,
            a ^ b,
            1 ^ (a ^ b),
            c ^ d,
            1 ^ (c ^ d),
            1 ^ a ^ b ^ c ^ d,
            a ^ b ^ c ^ d,
        ),
        axis=1,
    )
    return tests[np.arange(len(kind)), kind]


def build(en, ko, general):
    from rtm_repair_memotopic_cases import LANES, TRANSPORTS, _grid, accepts

    grid, probe = cache(_grid), cache(accepts)
    rng = np.random.default_rng(SEED)
    records = []
    for names, site in (("TRAIN", "north"), ("TEST", "south")):
        table = np.array([*getattr(en, names), *getattr(ko, names)])
        if table.shape != (16, 8):
            raise ValueError("Eight families per language")
        for line in rng.permutation(128):
            fam, kind = divmod(int(line), 8)
            pref, t, main, ally = map(int, rng.integers(2, size=4))
            args = TRANSPORTS[t], site, LANES[pref]

            def read(bit, args=args):
                return int(probe(*args, 2 + int(bit), args[2], 7))

            rows = []
            for s in rng.permutation(8):
                qty = int(s) // 4
                result = grid(*args, 2 + qty)[3]
                if result[0] != pref or result[1] != 6 + qty:
                    raise ValueError("Unexpected approval")
                rows.append(
                    [
                        read(main),
                        read(main ^ ((s >> 1) & 1)),
                        read(ally),
                        read(ally ^ (s & 1)),
                        int(result[1]) - 6,
                    ]
                )
            records.append((table[fam, kind], fam // 8, rows, fam, kind, pref, t))
    names = ("conditions", "language", "bits", "group", "kind", "lane", "transport")
    d = {
        k: np.asarray(v) for k, v in zip(names, zip(*records, strict=True), strict=True)
    }
    t = answers(d["bits"], d["kind"])
    rng = np.random.default_rng(SEED + 1)
    return dict(
        **d,
        train=t[:128],
        target=t[128:],
        general=general,
        steps=np.stack([rng.permutation(1024) for _ in range(2)]).reshape(-1, 16),
    )


def report():
    import rtm_repair_memofollow_en as en
    import rtm_repair_memofollow_ko as ko
    import rtm_repair_memointentpair_data as previous

    d = build(en, ko, io.load(previous.DEST, PINS[8143])["general"])
    public(d)
    return {
        "run": 8167,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8143]],
        "arms": ARMS,
        "layout": "North then south. Each wording has eight receipt combinations. The evaluation-only rush field follows a natural condition. Amount is explicit. Test target, group and kind withheld.",
    }, d


if __name__ == "__main__":
    io.save(DEST, *report())
