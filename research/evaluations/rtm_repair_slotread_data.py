"""R6910. Fresh tool operations and requests for a single-display readout."""

import numpy as np
import rtm_repair_dispatch_data as old

io, PINS, MODELS, SIGNS = old.io, old.PINS, old.MODELS, old.SIGNS
REG = "d3a9be7842cd95ed4b43bfd829bdbec4a414c92a"
SEED = 691006
METHODS = (
    "inside",
    "direct",
    "literal",
    "remove",
    "route",
    "lexical",
    "strong",
    "off",
    "swap",
    "oracle",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-slotread-{label}.json"


DEST = file(6910, "data")


def keys():
    j = np.random.default_rng(SEED).permutation(48)
    target, lang, version = np.unravel_index(j, (8, 2, 3))
    # Exactly six targets and six distractors per tool, balanced sides.
    side = (target + lang + version) % 2
    other = (target + 1 + 2 * version + lang) % 8
    pair = np.where(side[:, None] == [0, 1], target[:, None], other[:, None])
    return pair, side, lang, version


def report():
    from rtm_repair_slotread_queries import EN, KO
    from rtm_repair_slotread_tools import DESCRIPTIONS, library

    train = io.load(old.DEST, PINS[6898])
    task = np.array([EN, KO])
    pair, side, lang, version = keys()
    query = task[lang, pair[np.arange(48), side], version]
    if len(set(query)) != 48 or not (np.bincount(pair.ravel()) == 12).all():
        raise ValueError("Unbalanced tasks")
    prompts = []
    route = []
    for row, q, k in zip(pair, query, lang, strict=True):
        ask = (
            "Request: "
            + q
            + "\nIs the requested operation's option enabled?\nA. Enabled\nB. Disabled\nAnswer:"
            if not k
            else "요청: "
            + q
            + "\n요청한 작업의 옵션이 켜져 있나요?\nA. 켜짐\nB. 꺼짐\n답:"
        )
        choose = (
            "Request: " + q + "\nWhich operation is requested?\nAnswer:"
            if not k
            else "요청: " + q + "\n어떤 작업을 요청했나요?\n답:"
        )
        p = []
        r = []
        for a, b in (row, row[::-1]):
            x, y = DESCRIPTIONS[a], DESCRIPTIONS[b]
            p.append(f"Option: {x}. {old.PLACE}\nOption: {y}. {old.PLACE}\n{ask}")
            r.append(f"A. {x}\nB. {y}\n{choose}")
        prompts.append(p)
        route.append(r)
    records, outputs = library()
    if (outputs[..., 0] == outputs[..., 1]).any():
        raise ValueError("Missing paired outputs")
    return {
        "run": 6910,
        "registration": REG,
        "sources": [PINS[6898]],
        "seed": SEED,
        "methods": METHODS,
        "layout": "First 48 prompts repeat only R6898 training, then 48 unseen requests. Two orders each. Pair and route are evaluation only. No evaluation side array. Three physical probes per tool in disabled and enabled conditions.",
    }, {
        "prompt": np.concatenate([train["prompt"][:48], np.array(prompts)]),
        "train": train["train"],
        "route": np.array(route),
        "pair": pair,
        "flip": train["flip"],
        "inputs": records,
        "outputs": outputs,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
