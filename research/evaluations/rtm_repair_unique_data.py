"""R7081. Fresh requests without repeated inputs. Calibration stays frozen."""

import numpy as np
import rtm_repair_axisprobe_data as prev

io, PINS, MODELS = prev.io, prev.PINS, prev.MODELS
REG = "a66ade6de69c9d5385058312a8bb1b3d3f1ada7f"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-unique-{label}.json"


DEST = file(7081, "data")


def panel(bank, templates):
    from rtm_repair_casewrite_queries import DESCRIPTIONS
    from rtm_repair_casewrite_tools import _run
    from rtm_repair_exampleprobe_parse import parse
    from rtm_repair_iodelta_data import display

    roles, values, words = [np.random.default_rng(s) for s in (708101, 708102, 708103)]
    if bank.shape != (8, 32) or np.shape(templates) != (2, 8):
        raise ValueError("Incomplete inputs")
    shuffled = np.stack([values.permutation(row) for row in bank])
    wording = {
        (g, lng): iter(words.permutation(np.tile(np.arange(8), 2)))
        for g, lng in np.ndindex(8, 2)
    }
    index, prompt, example = [], [], []
    for block, g in np.ndindex(4, 8):
        for j, (lng, side, _) in enumerate(
            roles.permutation(np.array(list(np.ndindex(2, 2, 2))))
        ):
            x = shuffled[g, block * 8 + j]
            y = _run(g, side, x)
            if y == _run(g, 1 - side, x):
                raise ValueError("Uninformative example")
            v = next(wording[g, lng])
            index.append((g, lng, side, v))
            example.append((x, y))
            t = templates[lng][v].format(x=display(g, x), y=display(g, y))
            tail = (
                f"Request: {t}\nWhich operation was requested?\nAnswer:",
                f"요청: {t}\n어떤 작업을 요청했나요?\n답:",
            )[lng]
            a, b = DESCRIPTIONS[g]
            pair = [f"A. {a}\nB. {b}\n{tail}", f"A. {b}\nB. {a}\n{tail}"]
            if any(parse(p) != (x, y) for p in pair):
                raise ValueError("Changed visible example")
            prompt.append(pair)
    return np.array(index), np.array(prompt), np.array(example)


def report():
    from rtm_repair_axisprobe_policy import DEST as policy
    from rtm_repair_axisprobe_policy import FLIPS
    from rtm_repair_iodelta_policy import visible
    from rtm_repair_unique_inputs import inputs
    from rtm_repair_unique_text import GENERAL, TEMPLATES

    old = io.load(prev.DEST, PINS[7072])
    older = io.load(prev.prev.DEST, PINS[7066])
    transfer = io.load(prev.prev.prior.DEST, PINS[7057])
    frozen = io.load(policy, PINS[7075])
    bank = inputs()
    prev.prev.disjoint(
        transfer,
        old["historyExample"][old["historyIndex"][:, 2] == 0, 0],
        old["calibrationExample"][old["calibrationIndex"][:, 2] == 0, 0],
        older["example"][older["index"][:, 2] == 0, 0],
        old["example"][old["index"][:, 2] == 0, 0],
        *bank,
    )
    index, prompt, example = panel(bank, TEMPLATES)
    h = np.stack(
        [
            visible(
                dict(old, receipt=old["receipt"] * signs[old["historyIndex"][:, 3]]),
                prompt,
                index[:, :2],
            )
            for signs in FLIPS
        ]
    )
    return {
        "run": 7081,
        "registration": REG,
        "sources": [PINS[i] for i in (7057, 7066, 7072, 7075)],
        "layout": "Four blocks of 64 unique requests. Group, language, role, template. Separate seeds 708101, 708102, 708103 for roles, inputs, wording. Frozen R7075 regression weights and slopes. Character scores for clean, fully inverted, variant 0 and variant 1 inverted records.",
    }, dict(
        old,
        index=index,
        prompt=prompt,
        example=example,
        general=np.asarray(GENERAL),
        beta=frozen["beta"],
        slope=frozen["slope"],
        character=h,
    )


if __name__ == "__main__":
    io.save(DEST, *report())
