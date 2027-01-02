"""R8098. Frozen northern examples plus new independent southern services."""

import numpy as np
import rtm_repair_memotopic_data as first

io, PINS = first.io, first.PINS
MODELS = first.MODELS
ARMS = first.ARMS[:6]
SEED = 809801
REG = "eb51443173531429edf53c78307c55132b05a2f8"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotopicfresh-{label}.json"


DEST = file(8098, "data")


def public(d):
    idx = np.r_[np.arange(256), d["rows"]]
    if (
        not np.array_equal(idx[256:] // 8, np.repeat(np.arange(32, 64), 4))
        or not np.array_equal(idx[256:] % 2, np.tile([0, 1], 64))
        or not (idx[256:] % 8 >= 4).all()
        or np.unique(idx).size != 384
    ):
        raise ValueError("Invalid service order")
    return {
        k: d[k][idx]
        for k in ("keys", "cards", "query", "site", "preferred", "transport")
    }


def report():
    from rtm_repair_memotopic_cases import build
    from rtm_repair_memotopic_text import NORTH
    from rtm_repair_memotopicfresh_en import PAIRS as en
    from rtm_repair_memotopicfresh_ko import PAIRS as ko

    previous = io.load(first.DEST, PINS[8086])
    d = build(SEED, pairs=(NORTH, en + ko))
    d = {k: np.concatenate((previous[k][:256], v[256:])) for k, v in d.items()}
    flip = np.random.default_rng(SEED).permutation(np.repeat([0, 2], 16))
    d["rows"] = (np.arange(256, 512).reshape(32, 8)[:, 4:] ^ flip[:, None]).ravel()
    public(d)
    return {
        "run": 8098,
        "registration": REG,
        "sources": [PINS[8086]],
        "seed": SEED,
        "arms": ARMS,
        "layout": "Original 256 northern cases retained. New southern pairs, with the first card order balanced independently of the query. Evaluate only four ambiguous rows per provider with the preferred lane supplied.",
    }, d


if __name__ == "__main__":
    io.save(DEST, *report())
