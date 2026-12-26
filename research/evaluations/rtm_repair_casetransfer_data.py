"""R7057. Concrete examples replace intent descriptions, keeping the same case bank."""

import numpy as np
import rtm_repair_casewrite_data as prev

io, PINS, MODELS = prev.io, prev.PINS, prev.MODELS
REG = "122bdb23acafae6fbdc1e99a603c1b3b383996d0"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-casetransfer-{label}.json"


DEST = file(7057, "data")


def validate(example, index):
    from rtm_repair_casewrite_tools import _run

    if example.shape != (64, 2):
        raise ValueError("Missing example")
    for (x, y), (g, _, side, _) in zip(example, index, strict=True):
        if _run(g, side, x) != y or _run(g, 1 - side, x) == y:
            raise ValueError("Example does not determine a unique function")


def panel(old):
    import rtm_repair_casetransfer_en as en
    import rtm_repair_casetransfer_ko as ko
    from rtm_repair_casewrite_queries import DESCRIPTIONS

    index = np.array(list(np.ndindex(8, 2, 2, 2)))[
        np.random.default_rng(705713).permutation(64)
    ]
    prompts = prev.render(DESCRIPTIONS, (en.EN, ko.KO), index)
    examples = np.array(
        [(en.IO_EN, ko.IO_KO)[lang][g][side][v] for g, lang, side, v in index]
    )
    validate(examples, index)
    if np.isin(examples[:, 0], old["inputs"]).any():
        raise ValueError("Example repeated a probe")
    seen = set()
    for rows in [old["prompt"], old["history"], prompts]:
        for first, second in rows:
            pair = first.splitlines()
            if len(pair) != 5 or pair[2:] != second.splitlines()[2:]:
                raise ValueError("Invalid display order")
            # Lowercasing or case folding can erase the requested transformation.
            text = pair[2].partition(": ")[2]
            if not text or text in seen:
                raise ValueError("Repeated or empty request")
            seen.add(text)
    return dict(old, index=index, prompt=prompts, example=examples)


def report():
    data = panel(io.load(prev.DEST, PINS[7051]))
    return {
        "run": 7057,
        "registration": REG,
        "sources": [PINS[7051]],
        "layout": "R7051 history unchanged. Prompt gives a concrete requested transformation. Example stores the replay input and output, never passed to readers. The 64 rows are shuffled with seed 705713.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
