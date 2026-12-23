"""R8633. Held-out role swaps, in four independent, shuffled cache lifetimes."""

from collections import Counter

import numpy as np
import rtm_repair_memodayteach_data as prior

io, PINS, MODELS, SEEDS = prior.io, prior.PINS, prior.MODELS, prior.SEEDS
REG = "b882fe775ad7d3882e7f0db2119a4b5ec302ecb5"
SHUFFLE = 863301
NAMES = ("data", "extra", "qwen", "gemma", "score", "verify")
ARMS = ("mirror", "oriented", "direct", "uncached", "off", "stale")


def file(n, label):
    if n not in range(8633, 8639) or NAMES[n - 8633] != label:
        raise ValueError("Unknown role-swap round")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaymirror-{label}.json"


def read(n):
    if n not in range(8633, 8639):
        raise ValueError("Unknown round")
    return io.load(file(n, NAMES[n - 8633]), PINS[n])


def permutation():
    rng = np.random.default_rng(SHUFFLE)
    types = rng.permutation(64).reshape(4, 16)
    return np.concatenate(
        [rng.permutation((row[:, None] * 4 + np.arange(4)).ravel()) for row in types]
    )


def report():
    from rtm_repair_memodayanchor_names import normalize
    from rtm_repair_memodaymirror_text import bank, places
    from rtm_repair_memodayscope_data import cue
    from rtm_repair_memodayselect_data import read as first

    history = (
        first(8584),
        prior.previous.previous.read(8600),
        prior.previous.read(8614),
        prior.read(8623),
    )
    past = set(history[-1]["train"])
    for panel in history:
        past.update(panel["marked"])
    idx = permutation()
    text, names = np.array(bank())[idx], np.array(places())[idx]
    a, b = zip(
        *(normalize(t, p) for t, p in zip(text, names, strict=True)), strict=True
    )
    a, b = [np.array([cue(x) for x in seq]) for seq in (a, b)]
    if len(set(text)) != 256 or len(set(a)) != 128 or set(a) & past:
        raise ValueError("Require distinct held-out policies")
    for i in range(0, 256, 64):
        s = Counter(zip(a[i : i + 64], b[i : i + 64], strict=True))
        if len(s) != 32 or any(x == y or s[x, y] != 2 or s[y, x] != 2 for x, y in s):
            raise ValueError("Expected 16 role pairs per block")
    return {
        "run": 8633,
        "registration": REG,
        "sources": [PINS[i] for i in (*prior.HISTORY, 8623)],
        "shuffle": SHUFFLE,
        "layout": "Raw notices in arrival order. Each cache lifetime spans 16 distinct role pairs and 64 requests.",
    }, {
        "prompts": text,
        "places": names,
        "marked": a,
        "other": b,
        "general": history[-1]["general"],
    }


if __name__ == "__main__":
    io.save(file(8633, "data"), *report())
