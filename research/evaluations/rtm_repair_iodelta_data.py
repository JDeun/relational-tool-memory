"""R7066. Compare real outputs for one common input per pair, language and variant."""

import unicodedata

import numpy as np
import rtm_repair_casetransfer_data as prior

io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
REG = "a0834379d2cd3d7956d50363fec2e86fb5c09839"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-iodelta-{label}.json"


DEST = file(7066, "data")


def display(g, x):
    return " ".join(f"U+{ord(c):04X}" for c in x) if g == 7 else x


def panel(bank, templates, seed):
    from rtm_repair_casewrite_queries import DESCRIPTIONS
    from rtm_repair_casewrite_tools import _run
    from rtm_repair_exampleprobe_parse import parse

    index = np.array(list(np.ndindex(8, 2, 2, 2)))
    if seed is not None:
        index = index[np.random.default_rng(seed).permutation(64)]
    content = np.empty((2, 8, 2, 2), dtype=object)
    examples = []
    for g, lang, side, v in index:
        x = bank[g][lang][v]
        y = _run(g, side, x)
        examples.append((x, y))
        content[lang, g, side, v] = templates[lang][v].format(
            x=display(g, x), y=display(g, y)
        )
    examples = np.asarray(examples)
    prompts = prior.prev.render(DESCRIPTIONS, content, index)
    prior.validate(examples, index)
    for texts, pair in zip(prompts, examples, strict=True):
        if any(parse(t) != tuple(pair) for t in texts):
            raise ValueError("Visible operands changed")
    return index, prompts, examples


def disjoint(old, *collections):
    def normalize(value):
        return "".join(unicodedata.normalize("NFC", value).casefold().split())

    seen = {normalize(x) for x in [*old["inputs"].flat, *old["example"][:, 0]]}
    for bank in collections:
        rows = [normalize(x) for x in np.asarray(bank).flat]
        if len(rows) != 32 or len(set(rows)) != 32 or seen.intersection(rows):
            raise ValueError("Overlapping or missing inputs")
        seen.update(rows)


def report():
    import rtm_repair_iodelta_bank as bank
    import rtm_repair_iodelta_holdout as held

    old = io.load(prior.DEST, PINS[7057])
    disjoint(old, bank.SUPPORT, bank.CALIBRATION, held.INPUTS)
    data = {k: old[k] for k in ("inputs", "outputs", "signal")}
    data["historyIndex"], data["history"], data["historyExample"] = panel(
        bank.SUPPORT, bank.SUPPORT_TEXT, None
    )
    data["calibrationIndex"], data["calibration"], data["calibrationExample"] = panel(
        bank.CALIBRATION, bank.CALIBRATION_TEXT, 706621
    )
    data["index"], data["prompt"], data["example"] = panel(
        held.INPUTS, held.TEMPLATES, 706623
    )
    data["receipt"] = prior.prev.historic(data["outputs"], data["historyIndex"])
    return {
        "run": 7066,
        "registration": REG,
        "sources": [PINS[7057]],
        "layout": "Three separate panels. Each has 32 inputs with two requested outputs. Raw examples are for replay. Index fields are operation pair, language, side, variant. Candidate order is reversed in the second display. The history stays in canonical order. Calibration and test use independent permutations.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
