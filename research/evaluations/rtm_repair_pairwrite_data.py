"""R6844. New tickets with old labeled pairs as supervised training data."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "2640fd5b4629bf7486fa8306783bb97751ca2b97"
MODELS = ("qwen", "gemma")
READERS = ("internal", "tangent", "unpaired", "old", "off", "neutral")
SEED = 684401
ORDINARY = (
    "The capital of Peru is",
    "사과 두 개와 세 개를 합치면",
    "東京は日本の",
    "La capitale de la France est",
    "2 + 2 =",
    "def square(x):\n    return",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-pairwrite-{label}.json"


DEST = file(6844, "data")


def prepare():
    import rtm_repair_contrast_data as prior
    import rtm_repair_keymatch_data as archive
    from rtm_repair_recheck_en import EN
    from rtm_repair_recheck_ko import KO

    old = io.load(prior.DEST, PINS[6828])["prompt"]
    index = io.load(prior.file(6832, "score"), PINS[6832])["pairs"]
    pair = index.reshape(24, 2)
    unseen = io.load(archive.DEST, PINS[6817])["prompt"]
    seen = {x.split("\n")[0] for a in (old, unseen) for x in a.flat}
    body = np.stack((EN, KO), axis=1)
    if (
        body.shape != (6, 2, 2, 2)
        or len(set(body.flat)) != 48
        or not np.array_equal(np.sort(pair.ravel()), np.arange(48))
    ):
        raise ValueError("Expected 24 training pairs and 48 fresh prompts")
    display = []
    for k in np.random.default_rng(SEED).permutation(48):
        a, b, c, d = np.unravel_index(k, body.shape)
        template = old[48 + index[a, b, 0, 0]]
        title = (
            template[0, 0].partition(" update. ")[0] + " update. " + body[a, b, c, d]
        )
        if title in seen or "\n" in title:
            raise ValueError("Historical overlap")
        display.append(
            [[title + "\n" + s.partition("\n")[2] for s in row] for row in template]
        )
    text = np.asarray(display)
    if text.shape != (48, 2, 2) or len(set(text.flat)) != 192:
        raise ValueError("Repeated display")
    return {"prompt": text, "trainPairs": pair}


def report():
    return {
        "run": 6844,
        "registration": REG,
        "sources": [PINS[n] for n in (6817, 6828, 6832)],
        "seed": SEED,
        "models": MODELS,
        "ordinary": ORDINARY,
        "layout": "Historical pairs index the last 48 gradient rows of R6836 and R6837. New requests by ticket, question and placement. No new pairing or priority labels.",
    }, prepare()


if __name__ == "__main__":
    io.save(DEST, *report())
