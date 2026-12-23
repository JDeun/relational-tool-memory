"""R8614. New paired notices for deciding whether to skip a second reading."""

import numpy as np
import rtm_repair_memodaygain_data as previous

REG = "ed03fa8831ea6f8772862eee222bf002eb2bbade"
io, PINS, MODELS, NAMES, SEEDS = (
    previous.io,
    previous.PINS,
    previous.MODELS,
    previous.NAMES,
    previous.SEEDS,
)
SHUFFLE = 861401
ARMS = previous.ARMS
AUX = (*previous.AUX[:2], "fixedTwo", "independentF")
TIMED = (0, 25, 22, 24)


def file(n, label):
    if n not in range(8614, 8621) or label != NAMES[n - 8614]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaystop-{label}.json"


def read(n):
    if n not in range(8614, 8621):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8614]), PINS[n])


def report():
    from rtm_repair_memodayanchor_names import normalize
    from rtm_repair_memodayscope_data import cue
    from rtm_repair_memodaystop_text import bank, places

    base = previous.read(8600)
    notices = np.array(bank())
    index = np.random.default_rng(SHUFFLE).permutation(256)
    names = np.array(places())[index]
    marked, other = zip(
        *(normalize(t, p) for t, p in zip(notices[index], names, strict=True)),
        strict=True,
    )
    shown = np.array([cue(x) for x in marked])
    if (
        len(set(shown)) != 128
        or len(set(notices)) != 256
        or set(shown) & (set(base["marked"]) | set(base["train"]))
    ):
        raise ValueError("Unseen policy family required")
    out = {k: base[k] for k in ("train", "trainOther", "general")}
    out.update(
        prompts=notices[index],
        places=names,
        marked=shown,
        other=np.array([cue(x) for x in other]),
    )
    return {
        "run": 8614,
        "registration": REG,
        "sources": [PINS[8600]],
        "shuffle": SHUFFLE,
        "layout": "Unchanged rule question and train inputs, shuffled new policies without candidate values.",
    }, out


if __name__ == "__main__":
    io.save(file(8614, "data"), *report())
