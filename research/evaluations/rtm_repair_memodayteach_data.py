"""R8623. Fresh policies for single-notice distillation."""

import numpy as np
import rtm_repair_memodaystop_data as previous

REG = "1e9905749f23f3c5ba9b92e3d78e7187d32a28e2"
io, PINS, MODELS, NAMES, SEEDS = (
    previous.io,
    previous.PINS,
    previous.MODELS,
    previous.NAMES,
    previous.SEEDS,
)
SHUFFLE = 862301
ARMS = (
    "softInternal",
    "previous",
    "hardInternal",
    "softDirect",
    "hardDirect",
    "teacherTarget",
    "soft01",
    "soft10",
    "softH",
    "softF",
    "hardH",
    "off",
    "noEpisode",
    "noRelation",
    "copy",
    "softGateWrite",
    "dualInternal",
    "dualF",
    "hard01",
    "hardF",
    "hard10",
    "positiveOnly",
)
TIMED = (0, 3, 4, 16)
HISTORY = (8584, 8600, 8614)


def file(n, label):
    if n not in range(8623, 8630) or label != NAMES[n - 8623]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayteach-{label}.json"


def read(n):
    if n not in range(8623, 8630):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8623]), PINS[n])


def report():
    from rtm_repair_memodayanchor_names import normalize
    from rtm_repair_memodayscope_data import cue
    from rtm_repair_memodayselect_data import read as first
    from rtm_repair_memodayteach_text import bank, places

    base = previous.read(8614)
    past = (
        set(first(8584)["marked"])
        | set(previous.previous.read(8600)["marked"])
        | set(base["marked"])
    )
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
        or len(past) != 384
        or set(shown) & (past | set(base["train"]))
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
        "run": 8623,
        "registration": REG,
        "sources": [PINS[n] for n in HISTORY],
        "shuffle": SHUFFLE,
        "layout": "Unchanged rule question and train inputs, shuffled new policies without candidate values.",
    }, out


if __name__ == "__main__":
    io.save(file(8623, "data"), *report())
