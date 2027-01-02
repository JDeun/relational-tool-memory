"""R8584. Unseen policies with frozen wording for the explicit rule question."""

import numpy as np
import rtm_repair_memodayscope_data as prior

io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
REG = "36cab036dac1f04547dea79958e98d5b5566ade1"
SHUFFLE = 858401
ARMS = (
    "select",
    "single",
    "random",
    "linearH",
    "mlp",
    "ridgeH01",
    "ridgeH1",
    "ridgeF01",
    "ridgeF1",
    "frozen",
    "linearF",
    "off",
    "noEpisode",
    "noRelation",
    "copy",
    "confident",
    "always",
    "alwaysF",
    "proxy",
    "matched",
    "maskF",
    "singleF",
)
SEEDS = prior.SEEDS
TIMED = (0, 10, 17, 21)


def file(n, label):
    if n not in range(8584, 8591) or label != NAMES[n - 8584]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayselect-{label}.json"


def read(n):
    if n not in range(8584, 8591):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8584]), PINS[n])


def report():
    import rtm_repair_memodayrank_data as previous
    from rtm_repair_memodayanchor_names import normalize
    from rtm_repair_memodayselect_text import bank, places

    base = previous.read(8570)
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
        "run": 8584,
        "registration": REG,
        "sources": [PINS[8570]],
        "shuffle": SHUFFLE,
        "layout": "Unchanged rule question and train inputs, shuffled new policies without candidate values.",
    }, out


if __name__ == "__main__":
    io.save(file(8584, "data"), *report())
