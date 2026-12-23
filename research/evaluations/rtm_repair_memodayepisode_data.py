"""R8667. New policies and names with an independent order history."""

import numpy as np
import rtm_repair_memodaystatus_data as prior

REG = "933841c1c66dbcbfd36e09a426823d4a759662c3"
io, PINS, MODELS, SEEDS = prior.io, prior.PINS, prior.MODELS, prior.SEEDS
NAMES, GRID = prior.NAMES, prior.GRID
ARMS = (*prior.ARMS[:9], "noEpisode", "wrong", "restored", "compiled", "dictionary")


def file(n, label):
    if n not in range(8667, 8674) or NAMES[n - 8667] != label:
        raise ValueError("Unexpected previous-order test")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayepisode-{label}.json"


def read(n):
    if n not in range(8667, 8674):
        raise ValueError("Unknown evidence run")
    return io.load(file(n, NAMES[n - 8667]), PINS[n])


def permutation():
    return np.random.default_rng(866701).permutation(256)


def report():
    from rtm_repair_memodayepisode_cases import TEST

    old = prior.read(8657)
    test = np.asarray(TEST)
    if test.shape != (32, 2, 4):
        raise ValueError("Expected 32 bilingual four-rule families")
    lines = test.ravel()[permutation()]
    if len(set(lines)) != 256 or set(lines) & (set(old["train"]) | set(old["test"])):
        raise ValueError("Duplicate or reused test notice")
    return {
        "run": 8667,
        "registration": REG,
        "sources": [PINS[8657]],
        "shuffle": 866701,
        "layout": "New shuffled policy families. R8657 training, questions and inactive controls.",
    }, {
        **old,
        "test": lines,
        "prompts": np.array([prior.cue(x) for x in lines]),
    }


if __name__ == "__main__":
    io.save(file(8667, "data"), *report())
