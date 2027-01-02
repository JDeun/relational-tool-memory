"""R8143. Independent services paired across wording, display order and state."""

import numpy as np
import rtm_repair_memopairwrite_data as first

io, PINS, MODELS = first.io, first.PINS, first.MODELS
REG = "66c7253e15279496c577f903a5d141d517b56728"
SEED = 814301
ARMS = (
    "selected",
    "opposite",
    "soft",
    "off",
    "external",
    "noJoint",
    "noIndividuals",
    "corrupt",
    "restore",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memointentpair-{label}.json"


DEST = file(8143, "data")


def public(d):
    v = first.public(d)
    for k in ("keys", "site", "transport", "preferred", "cards"):
        np.testing.assert_array_equal(v[k][512:1024], v[k][1024:])
    return v


def build(old, pairs):
    from rtm_repair_memodriftpair_data import VISIBLE, panel

    def cases(column):
        return panel(
            "south",
            tuple(tuple((row[0], row[column]) for row in pair) for pair in pairs),
            SEED,
        )

    plain, hard = cases(1), cases(2)
    for k in plain.keys() - {"query"}:
        np.testing.assert_array_equal(plain[k], hard[k])
    text = [s for pair in pairs for entry in pair for s in entry]
    used = set(old["query"]) | set(old["cards"].flat)
    if len(set(text)) != 192 or set(text) & used:
        raise ValueError("Expected 64 fresh descriptions and 128 fresh requests")
    arrays = {
        k: np.concatenate([old[k][:512], plain[k], hard[k]])
        for k in (*VISIBLE, "match")
    }
    return dict(
        **arrays,
        target=plain["target"],
        allowed=plain["allowed"],
        **{k: old[k] for k in ("train", "steps", "general")},
    )


def report():
    from rtm_repair_memointentpair_en import PAIRS as en
    from rtm_repair_memointentpair_ko import PAIRS as ko

    data = build(io.load(first.DEST, PINS[8122]), en + ko)
    public(data)
    return {
        "run": 8143,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8122]],
        "arms": ARMS,
        "layout": "Original north for scaling, then fresh southern services with plain and explicit declined alternatives. Every provider has two orders and two queries under four possible service changes. No test quantities, match or permission masks in the reader.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
