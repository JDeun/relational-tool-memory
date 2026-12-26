"""R8518. Paired bilingual policy notices in blind presentation order."""

import numpy as np
import rtm_repair_memodaythird_data as prior

io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
REG = "6b76231b919b9a1c59da561ac075e18d1f671b7f"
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
    if n not in range(8518, 8525) or label != NAMES[n - 8518]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycontext-{label}.json"


def read(n):
    if n not in range(8518, 8525):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8518]), PINS[n])


def report():
    import rtm_repair_memodaypair_data as base
    from rtm_repair_memodaycontext_text import bank

    train, test = bank("train"), bank("test")
    if (len(train), len(test), len(set(train + test))) != (128, 256, 384):
        raise ValueError("Expected distinct, disjoint prompts")
    return {
        "run": 8518,
        "registration": REG,
        "sources": [PINS[8383]],
        "permutation": 851803,
        "layout": "Training prompts in family, language, permutation, destination order. Test strings shuffled individually. Only their text is encoded.",
    }, {
        "trainPrompts": np.array(train),
        "prompts": np.random.default_rng(851803).permutation(test),
        "general": base.read(8383)["general"],
    }


if __name__ == "__main__":
    io.save(file(8518, "data"), *report())
