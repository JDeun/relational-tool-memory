"""R8532. Paired bilingual policy notices in blind presentation order."""

import numpy as np
import rtm_repair_memodaythird_data as prior

io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
REG = "175358a115dcf36364317a79dd8afc9421ff2988"
ARMS = (
    "internal",
    "external",
    "direct",
    "binary",
    "extract",
    "ridgeH01",
    "ridgeH1",
    "ridgeF01",
    "ridgeF1",
    "off",
    "noEpisode",
    "noRelation",
    "fixed",
    "joint",
    "jointExternal",
    "jointDirect",
    "jointNoEpisode",
    "jointNoRelation",
    "additive",
)
SEEDS = (851811, 851812, 851813)


def file(n, label):
    if n not in range(8532, 8539) or label != NAMES[n - 8532]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaydual-{label}.json"


def read(n):
    if n not in range(8532, 8539):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8532]), PINS[n])


PATHS = ("internal", "external", "direct")


def report():
    import rtm_repair_memodayanchor_data as anchor
    import rtm_repair_memodaycontext_data as base
    from rtm_repair_memodayanchor_names import normalize
    from rtm_repair_memodaydual_text import bank, places

    previous = base.read(8518)
    held = anchor.read(8525)
    train, test = bank("train"), bank("test")
    if (
        not np.array_equal(train, previous["trainPrompts"])
        or set(test) & (set(previous["prompts"]) | set(held["prompts"]))
        or len(set(train + test)) != 384
    ):
        raise ValueError("Expected same training bank and fresh held-out notices")
    out = {"general": previous["general"]}
    for split, lines, keys in (
        (
            "train",
            train,
            ("trainPrompts", "trainPlaces", "trainMarked", "trainOpposite"),
        ),
        ("test", test, ("prompts", "places", "marked", "opposite")),
    ):
        order = (
            np.arange(len(lines))
            if split == "train"
            else np.random.default_rng(853203).permutation(len(lines))
        )
        text, names = np.asarray(lines)[order], np.asarray(places(split))[order]
        marked, opposite = zip(
            *(normalize(x, p) for x, p in zip(text, names, strict=True)), strict=True
        )
        for key, val in zip(keys, (text, names, marked, opposite), strict=True):
            out[key] = np.array(val)
    if len(set(out["marked"])) != 128 or set(out["marked"]) & (
        set(out["trainMarked"]) | set(held["marked"])
    ):
        raise ValueError("Overlapping marked bank")
    return {
        "run": 8532,
        "registration": REG,
        "sources": [PINS[8518], PINS[8525]],
        "permutation": 853203,
        "layout": "Each shuffled test request contains two unordered place names. Mark current and other regions locally, then swap only their policy mentions. No indexing of paired prompts.",
    }, out


if __name__ == "__main__":
    io.save(file(8532, "data"), *report())
