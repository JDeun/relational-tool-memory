"""R8570. Unseen policies with frozen wording for the explicit rule question."""

import numpy as np
import rtm_repair_memodayscope_data as prior

io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
REG = "5b67d5a5e7e4bc664251696fcfbef2bf8ba3d44c"
SHUFFLE = 857001
ARMS = prior.ARMS + ("static", "matched", "proxy", "reversedEdit")
SEEDS = prior.SEEDS
TIMED = (0, 14, 19, 20)


def file(n, label):
    if n not in range(8570, 8577) or label != NAMES[n - 8570]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayrank-{label}.json"


def read(n):
    if n not in range(8570, 8577):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8570]), PINS[n])


def report():
    from rtm_repair_memodayanchor_names import normalize
    from rtm_repair_memodayrank_text import bank, places

    base = prior.read(8563)
    notices = np.array(bank())
    index = np.random.default_rng(SHUFFLE).permutation(256)
    names = np.array(places())[index]
    marked, other = zip(
        *(normalize(t, p) for t, p in zip(notices[index], names, strict=True)),
        strict=True,
    )
    shown = np.array([prior.cue(x) for x in marked])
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
        other=np.array([prior.cue(x) for x in other]),
    )
    return {
        "run": 8570,
        "registration": REG,
        "sources": [PINS[8563]],
        "shuffle": SHUFFLE,
        "layout": "Unchanged rule question and train inputs, shuffled new policies without candidate values.",
    }, out


if __name__ == "__main__":
    io.save(file(8570, "data"), *report())
