"""R8539. Paired bilingual policy notices in blind presentation order."""

import numpy as np
import rtm_repair_memodaythird_data as prior

io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
REG = "a71facbfed90c7c48e8eda07a57e938f7993e143"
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
    "attention",
    "headExternal",
    "headDirect",
    "noEpisodeKV",
    "noRelationKV",
    "swapKV",
    "swapValues",
    "equalKeys",
    "massChoice",
    "halfPrior",
)
SEEDS = (851811, 851812, 851813)


def file(n, label):
    if n not in range(8539, 8546) or label != NAMES[n - 8539]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaykeys-{label}.json"


def read(n):
    if n not in range(8539, 8546):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8539]), PINS[n])


PATHS = ("internal", "external", "direct")


def report():
    import rtm_repair_memodayanchor_data as anchor
    import rtm_repair_memodaycontext_data as base
    from rtm_repair_memodayanchor_names import normalize
    from rtm_repair_memodaykeys_text import bank, places

    previous = base.read(8518)
    held = anchor.read(8525)
    import rtm_repair_memodaydual_data as dual

    recent = dual.read(8532)
    train, test = bank("train"), bank("test")
    if (
        not np.array_equal(train, previous["trainPrompts"])
        or set(test)
        & (set(previous["prompts"]) | set(held["prompts"]) | set(recent["prompts"]))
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
            else np.random.default_rng(853903).permutation(len(lines))
        )
        text, names = np.asarray(lines)[order], np.asarray(places(split))[order]
        marked, opposite = zip(
            *(normalize(x, p) for x, p in zip(text, names, strict=True)), strict=True
        )
        for key, val in zip(keys, (text, names, marked, opposite), strict=True):
            out[key] = np.array(val)
    if len(set(out["marked"])) != 128 or set(out["marked"]) & (
        set(out["trainMarked"]) | set(held["marked"]) | set(recent["marked"])
    ):
        raise ValueError("Overlapping marked bank")
    return {
        "run": 8539,
        "registration": REG,
        "sources": [PINS[8518], PINS[8525], PINS[8532]],
        "permutation": 853903,
        "layout": "Each shuffled test request contains two unordered place names. Mark current and other regions locally, then swap only their policy mentions. No indexing of paired prompts.",
    }, out


if __name__ == "__main__":
    io.save(file(8539, "data"), *report())
