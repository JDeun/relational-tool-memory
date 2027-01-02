"""R8641. Fresh clauses with independently set obligations at two destinations."""

import numpy as np
import rtm_repair_memodaymirror_data as old

REG = "1898b8175c8b54b4177c6b61eb33dcd4657a35e8"
io, PINS, MODELS, SEEDS = old.io, old.PINS, old.MODELS, old.SEEDS
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = (
    "joint",
    "prior",
    "direct",
    "single",
    "difference",
    "shared",
    "weakPenalty",
    "off",
    "lexical",
)
SHUFFLE = 864101


def file(n, label):
    if n not in range(8641, 8648) or NAMES[n - 8641] != label:
        raise ValueError("Unknown independent-policy run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayboth-{label}.json"


def read(n):
    if n not in range(8641, 8648):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8641]), PINS[n])


def permutation():
    return np.random.default_rng(SHUFFLE).permutation(512)


def render(families):
    from rtm_repair_memodayanchor_names import normalize
    from rtm_repair_memodayscope_data import cue

    rows = []
    for en, ko, eng, kor in families:
        for names, t in ((en, eng), (ko, kor)):
            for a in (0, 1):
                for b in (0, 1):
                    for place in names:
                        text = " ".join((t[a], t[2 + b], t[4])).format(
                            a=names[0], b=names[1], target=place
                        )
                        pair = tuple(sorted(names))
                        x, y = normalize(text, pair)
                        rows.append((text, pair, cue(x), cue(y)))
    words, loc, shown, other = map(np.array, zip(*rows, strict=True))
    if not np.array_equal(shown[np.arange(len(words)) ^ 1], other) or len(
        set(shown)
    ) != len(words):
        raise ValueError("Only unique, correctly reversed policy pairs")
    return {"prompts": words, "places": loc, "marked": shown, "other": other}


def report():
    from rtm_repair_memodayboth_cases import TEST
    from rtm_repair_memodayboth_examples import TRAIN

    tr, ev = render(TRAIN), render(TEST)
    previous = old.read(8633)
    if (
        len(TRAIN) != 16
        or len(TEST) != 32
        or set(tr["marked"]) & set(ev["marked"])
        or set(tr["places"].ravel()) & set(ev["places"].ravel())
        or set(ev["marked"]) & set(previous["marked"])
    ):
        raise ValueError("Expected disjoint train and evaluation panels")
    shown = {key: x[permutation()] for key, x in ev.items()}
    shown.update(
        train=tr["marked"], trainOther=tr["other"], general=previous["general"]
    )
    return {
        "run": 8641,
        "registration": REG,
        "sources": [PINS[8633]],
        "shuffle": SHUFFLE,
        "layout": "Test policies shuffled with no test source keys. Training row pairs differ only in the destination.",
    }, shown


if __name__ == "__main__":
    io.save(file(8641, "data"), *report())
