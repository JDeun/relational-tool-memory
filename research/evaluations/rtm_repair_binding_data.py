"""R6879. Put feature descriptions before requests in both languages."""

from collections import Counter

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "4ebac757b668ffa60897ad67ba3ede62b16c2ecc"
MODELS = ("qwen", "gemma")
READERS = ("internal", "tangent", "unpaired", "off", "placebo", "lexical")
SEED = 687901
SCALE = 0.2
MARKER = "Record one. Record two."


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-binding-{label}.json"


DEST = file(6879, "data")


def reorder(s, title=None):
    old, a, b, question, answer = s.split("\n")
    if not (a.startswith("A. ") and b.startswith("B. ") and answer == "Answer:"):
        raise ValueError("Wrong request format")
    return "\n".join((a, b, MARKER, old if title is None else title, question, answer))


def prepare():
    import rtm_repair_contrast_data as prior
    import rtm_repair_pairwrite_data as archive
    from rtm_repair_binding_en import EN
    from rtm_repair_binding_ko import KO

    old = io.load(archive.DEST, PINS[6844])["prompt"]
    pairs = io.load(archive.file(6848, "score"), PINS[6848])["pairs"]
    previous = io.load(prior.DEST, PINS[6828])["prompt"]
    seen = {s.split("\n")[0] for arr in (old, previous) for s in arr.flat}
    body = np.stack((EN, KO), axis=1)
    if (
        pairs.shape != (6, 2, 2, 2)
        or body.shape != pairs.shape
        or len(set(body.flat)) != 48
    ):
        raise ValueError("Need 24 fresh request pairs")
    for x, y in body.reshape(-1, 2):
        if Counter(x.split()) != Counter(y.split()):
            raise ValueError("Paired tickets must use identical word counts")
    display = [[[reorder(s) for s in row] for row in t] for t in old]
    for k in np.random.default_rng(SEED).permutation(48):
        a, b, c, d = np.unravel_index(k, body.shape)
        template = old[pairs[a, b, 0, 0]]
        title = (
            template[0, 0].partition(" update. ")[0] + " update. " + body[a, b, c, d]
        )
        if title in seen or "\n" in title:
            raise ValueError("Historical overlap")
        display.append([[reorder(s, title) for s in row] for row in template])
    prompts = np.asarray(display)
    if prompts.shape != (96, 2, 2) or len(set(prompts.flat)) != 384:
        raise ValueError("Incomplete or duplicate tickets")
    return {"prompt": prompts, "trainPairs": pairs.reshape(24, 2)}


def report():
    return {
        "run": 6879,
        "registration": REG,
        "sources": [PINS[n] for n in (6828, 6844, 6848)],
        "seed": SEED,
        "models": MODELS,
        "readers": READERS,
        "layout": "48 previously labeled requests followed by 48 shuffled new requests. Role then placement. Training pairs only.",
    }, prepare()


if __name__ == "__main__":
    io.save(DEST, *report())
