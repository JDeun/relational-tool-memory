"""R8525. Paired bilingual policy notices in blind presentation order."""

import numpy as np
import rtm_repair_memodaythird_data as prior

io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
REG = "5e0c9c5412b6fc32dcf880b2ce797aea0955e781"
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
)
SEEDS = (851811, 851812, 851813)


def file(n, label):
    if n not in range(8525, 8532) or label != NAMES[n - 8525]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayanchor-{label}.json"


def read(n):
    if n not in range(8525, 8532):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8525]), PINS[n])


PATHS = ("raw", "marked", "contrast")


def report():
    import rtm_repair_memodaycontext_data as base
    from rtm_repair_memodayanchor_names import normalize
    from rtm_repair_memodayanchor_text import bank, places

    previous = base.read(8518)
    train, test = bank("train"), bank("test")
    if (
        not np.array_equal(train, previous["trainPrompts"])
        or set(test) & set(previous["prompts"])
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
            else np.random.default_rng(852503).permutation(len(lines))
        )
        text, names = np.asarray(lines)[order], np.asarray(places(split))[order]
        marked, opposite = zip(
            *(normalize(x, p) for x, p in zip(text, names, strict=True)), strict=True
        )
        for key, val in zip(keys, (text, names, marked, opposite), strict=True):
            out[key] = np.array(val)
    return {
        "run": 8525,
        "registration": REG,
        "sources": [PINS[8518]],
        "permutation": 852503,
        "layout": "Each shuffled test request contains two unordered place names. Mark current and other regions locally, then swap only their policy mentions. No indexing of paired prompts.",
    }, out


if __name__ == "__main__":
    io.save(file(8525, "data"), *report())
