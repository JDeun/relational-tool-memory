"""R8702. Independently authored notices with two conditional consequences."""

import numpy as np
import rtm_repair_memodaysubject_data as prior

REG = "0515533de14633b0178c1d7de39a6e7b8fd74cd6"
io, PINS, MODELS, SEEDS = prior.io, prior.PINS, prior.MODELS, prior.SEEDS
NAMES, GRID = prior.NAMES, prior.GRID
ARMS = (*prior.ARMS, "previousSymmetric")
PROFILE = {
    **prior.PROFILE,
    "pairedTraining": True,
    "anchorCount": 64,
    "conflictingAnchors": 48,
}


def file(n, label):
    if n not in range(8702, 8709) or NAMES[n - 8702] != label:
        raise ValueError("Unknown paired training experiment")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfocus-{label}.json"


def read(n):
    if n not in range(8702, 8709):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8702]), PINS[n])


def permutation():
    return np.random.default_rng(870201).permutation(256)


def report():
    from rtm_repair_memodayfocus_english import ENGLISH
    from rtm_repair_memodayfocus_korean import KOREAN
    from rtm_repair_memodaystatus_data import cue
    from rtm_repair_memodaysubject_swap import partners

    old = prior.read(8681)
    full = np.stack([ENGLISH, KOREAN], axis=1)
    if full.shape != (32, 2, 4):
        raise ValueError("Need two independent sets of 32 four-way notices")
    for lang, key, other in ((0, "carrier", "warehouse"), (1, "운송사", "창고")):
        for j in range(4):
            is_first = sum(t.index(key) < t.index(other) for t in full[:, lang, j])
            if is_first != 16:
                raise AssertionError("Unbalanced subject positions")
    lines = full.ravel()[permutation()]
    if set(lines) & (set(old["test"]) | set(old["train"])):
        raise ValueError("Duplicate notice")
    return {
        "run": 8702,
        "registration": REG,
        "sources": [PINS[8681]],
        "shuffle": 870201,
        "layout": "Old training split, new English and Korean notices with two conditional consequences. Matched by literal noun exchange only.",
    }, {
        **old,
        "test": lines,
        "prompts": np.array([cue(x) for x in lines]),
        "swap": partners(lines),
    }


if __name__ == "__main__":
    io.save(file(8702, "data"), *report())
